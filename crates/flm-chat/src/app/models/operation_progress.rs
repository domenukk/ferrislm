//! Global [`crate::events::OperationProgress`] history ring buffer and in-flight download cancellation registry (`L80.H.7`).

/// Maximum number of [`crate::events::OperationProgress`] frames retained in the global ring buffer (`L80.H.7`).
const MAX_OPERATION_PROGRESS_HISTORY: usize = 256;

type ProgressRing = std::sync::Mutex<std::collections::VecDeque<crate::events::OperationProgress>>;
type CancelMap =
    std::sync::Mutex<std::collections::HashMap<String, (u64, tokio::sync::watch::Sender<bool>)>>;
type SingleFlightDownloadLocks =
    std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<tokio::sync::Mutex<()>>>>;

pub(crate) fn acquire_model_download_lock_by_key(
    key: &str,
) -> std::sync::Arc<tokio::sync::Mutex<()>> {
    static LOCKS: std::sync::OnceLock<SingleFlightDownloadLocks> = std::sync::OnceLock::new();
    let map_mutex = LOCKS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let mut guard = map_mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::sync::Arc::clone(
        guard
            .entry(key.to_owned())
            .or_insert_with(|| std::sync::Arc::new(tokio::sync::Mutex::new(()))),
    )
}

pub(crate) fn acquire_model_download_lock(
    id_or_url: &str,
) -> std::sync::Arc<tokio::sync::Mutex<()>> {
    let key = canonical_download_cancel_key(id_or_url);
    acquire_model_download_lock_by_key(&key)
}

pub(crate) struct DeleteDownloadGuards {
    primary: tokio::sync::OwnedMutexGuard<()>,
    secondary: Option<tokio::sync::OwnedMutexGuard<()>>,
}

impl DeleteDownloadGuards {
    pub(crate) const fn single(primary: tokio::sync::OwnedMutexGuard<()>) -> Self {
        Self {
            primary,
            secondary: None,
        }
    }

    pub(crate) const fn pair(
        primary: tokio::sync::OwnedMutexGuard<()>,
        secondary: tokio::sync::OwnedMutexGuard<()>,
    ) -> Self {
        Self {
            primary,
            secondary: Some(secondary),
        }
    }

    pub(crate) fn release(self) {
        drop(self.secondary);
        drop(self.primary);
    }
}

pub(crate) struct DeleteModelLockState {
    pub(crate) guards: DeleteDownloadGuards,
    pub(crate) base_dir: std::path::PathBuf,
    pub(crate) entry_opt: Option<crate::catalogue::ModelEntry>,
}

fn next_download_cancel_generation() -> u64 {
    static GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

const HUB_SLUG_DOUBLE_UNDERSCORE_SEP: &str = "__";

/// Normalizes a model identifier or Hugging Face repository slug to a canonical cancellation key.
#[must_use]
pub(crate) fn canonical_download_cancel_key(id_or_url: &str) -> String {
    let trimmed = id_or_url.trim();
    let candidate = if !trimmed.contains('/')
        && !trimmed.contains("://")
        && let Some((owner, repo)) = trimmed.split_once(HUB_SLUG_DOUBLE_UNDERSCORE_SEP)
        && !owner.is_empty()
        && !repo.is_empty()
    {
        std::borrow::Cow::Owned(format!("{owner}/{repo}"))
    } else {
        std::borrow::Cow::Borrowed(trimmed)
    };
    match flm_get::HubSource::parse(&candidate) {
        Ok(source) => source.repo_id.folder_name().to_ascii_lowercase(),
        Err(err) => {
            tracing::trace!(
                error = %err,
                trimmed,
                "id_or_url is a local model id rather than a Hub repo"
            );
            trimmed.to_ascii_lowercase()
        }
    }
}

fn global_operation_progress_history() -> &'static ProgressRing {
    static HISTORY: std::sync::OnceLock<ProgressRing> = std::sync::OnceLock::new();
    HISTORY.get_or_init(|| {
        std::sync::Mutex::new(std::collections::VecDeque::with_capacity(
            MAX_OPERATION_PROGRESS_HISTORY,
        ))
    })
}

fn global_operation_progress_tx()
-> &'static tokio::sync::broadcast::Sender<crate::events::OperationProgress> {
    static TX: std::sync::OnceLock<
        tokio::sync::broadcast::Sender<crate::events::OperationProgress>,
    > = std::sync::OnceLock::new();
    TX.get_or_init(|| tokio::sync::broadcast::channel(MAX_OPERATION_PROGRESS_HISTORY).0)
}

/// Records an [`crate::events::OperationProgress`] frame in the global history ring and broadcasts it (`L80.H.7`).
pub fn record_global_operation_progress(progress: crate::events::OperationProgress) {
    {
        let mut guard = global_operation_progress_history()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.len() >= MAX_OPERATION_PROGRESS_HISTORY {
            guard.pop_front();
        }
        guard.push_back(progress.clone());
    }
    if let Err(err) = global_operation_progress_tx().send(progress) {
        tracing::trace!("no active global operation progress subscribers: {err}");
    }
}

/// Subscribes to the global [`crate::events::OperationProgress`] broadcast stream (`L80.H.7`).
#[must_use]
pub fn subscribe_operation_progress()
-> tokio::sync::broadcast::Receiver<crate::events::OperationProgress> {
    global_operation_progress_tx().subscribe()
}

/// Returns a snapshot of all retained [`crate::events::OperationProgress`] frames (`L80.H.7`).
#[must_use]
pub fn recent_operation_progress() -> Vec<crate::events::OperationProgress> {
    global_operation_progress_history()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .cloned()
        .collect()
}

/// Clears the global [`crate::events::OperationProgress`] history ring (`L80.H.7`).
pub fn clear_operation_progress_history() {
    global_operation_progress_history()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
}

fn active_download_registry() -> &'static CancelMap {
    static REGISTRY: std::sync::OnceLock<CancelMap> = std::sync::OnceLock::new();
    REGISTRY.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Registers an in-flight download cancellation token for `id_or_url` (`L80.H.7`).
#[must_use]
pub fn register_download_cancellation(id_or_url: &str) -> tokio::sync::watch::Receiver<bool> {
    register_download_cancellation_guarded(id_or_url).1
}

/// Registers an in-flight download cancellation token along with a generation ID so only the
/// owning download task unregisters its entry (`L80.H.7`).
#[must_use]
pub(crate) fn register_download_cancellation_guarded(
    id_or_url: &str,
) -> (u64, tokio::sync::watch::Receiver<bool>) {
    let (tx, rx) = tokio::sync::watch::channel(false);
    let generation = next_download_cancel_generation();
    let key = canonical_download_cancel_key(id_or_url);
    active_download_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key, (generation, tx));
    (generation, rx)
}

/// Unregisters an in-flight download cancellation token for `id_or_url` (`L80.H.7`).
pub fn unregister_download_cancellation(id_or_url: &str) {
    let key = canonical_download_cancel_key(id_or_url);
    active_download_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&key);
}

/// Unregisters an in-flight download cancellation token only if its generation matches `generation`.
pub(crate) fn unregister_download_cancellation_guarded(id_or_url: &str, generation: u64) {
    let key = canonical_download_cancel_key(id_or_url);
    let mut guard = active_download_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard
        .get(&key)
        .is_some_and(|(stored_gen, _)| *stored_gen == generation)
    {
        guard.remove(&key);
    }
}

/// Signals cancellation for an active download matching `id_or_url` (or `"*"` for all active downloads) (`L80.H.7`).
#[must_use]
pub fn cancel_registered_download(id_or_url: &str) -> bool {
    let trimmed = id_or_url.trim();
    if trimmed.is_empty() || trimmed == "*" {
        let senders: Vec<tokio::sync::watch::Sender<bool>> = active_download_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drain()
            .map(|pair| pair.1.1)
            .collect();
        let any = !senders.is_empty();
        for tx in senders {
            if let Err(err) = tx.send(true) {
                tracing::debug!("download cancellation receiver already dropped: {err}");
            }
        }
        return any;
    }
    let key = canonical_download_cancel_key(trimmed);
    let removed = active_download_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&key);
    if let Some((_, tx)) = removed {
        if let Err(err) = tx.send(true) {
            tracing::debug!("download cancellation receiver already dropped: {err}");
        }
        return true;
    }
    false
}

pub(super) fn push_unique_ci(out: &mut Vec<String>, candidate: &str) {
    let trimmed = candidate.trim();
    if !trimmed.is_empty()
        && !out
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(trimmed))
    {
        out.push(trimmed.to_owned());
    }
}

pub(super) fn is_single_normal_segment(name: &str) -> bool {
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
        || name.contains('\0')
    {
        return false;
    }
    let mut comps = std::path::Path::new(name).components();
    matches!(comps.next(), Some(std::path::Component::Normal(_))) && comps.next().is_none()
}

pub(super) fn entry_is_direct_child_of_base(
    base_dir: &std::path::Path,
    entry_path: &std::path::Path,
) -> bool {
    let Some(parent) = entry_path.parent() else {
        return false;
    };
    if parent == base_dir {
        return true;
    }
    match (
        std::fs::canonicalize(parent),
        std::fs::canonicalize(base_dir),
    ) {
        (Ok(p), Ok(b)) => p == b,
        (Err(err), _) | (_, Err(err)) => {
            tracing::trace!(parent = %parent.display(), base = %base_dir.display(), error = %err, "canonicalize failed checking direct child of base_dir");
            false
        }
    }
}

pub(super) fn entry_is_inside_base(
    base_dir: &std::path::Path,
    entry_path: &std::path::Path,
) -> bool {
    let Some(parent) = entry_path.parent() else {
        return false;
    };
    if parent == base_dir {
        return true;
    }
    match (
        std::fs::canonicalize(parent),
        std::fs::canonicalize(base_dir),
    ) {
        (Ok(p), Ok(b)) => p.starts_with(b),
        (Err(err), _) | (_, Err(err)) => {
            tracing::trace!(parent = %parent.display(), base = %base_dir.display(), error = %err, "canonicalize failed checking containment in base_dir");
            let has_parent_dir = entry_path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir));
            !has_parent_dir && parent.starts_with(base_dir)
        }
    }
}
