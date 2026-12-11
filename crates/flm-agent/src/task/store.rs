#![forbid(unsafe_code)]
//! Task store trait, atomic file-backed implementation, and in-memory test store.
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
use std::{collections::HashMap, future::Future, pin::Pin, sync::Arc};

#[cfg(not(target_arch = "wasm32"))]
use fast_rands::Rand;
#[cfg(not(target_arch = "wasm32"))]
use tokio::io::AsyncWriteExt;
use tokio::sync::RwLock;

#[cfg(not(target_arch = "wasm32"))]
use crate::names::{DIR_TASKS, EXT_JSON, TMP_FILE_SUFFIX};
use crate::task::{
    error::TaskError,
    types::{TaskId, TaskRecord},
};

/// Boxed pinned future for asynchronous task store operations.
pub type TaskStoreFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T, TaskError>> + Send + 'a>>;

/// Storage interface for durable task records and write-ahead checkpoints.
pub trait TaskStore: Send + Sync {
    /// Persists a task record atomically to storage with fsync.
    fn save_task<'a>(&'a self, record: &'a TaskRecord) -> TaskStoreFuture<'a, ()>;

    /// Loads a task record by its ID.
    fn load_task<'a>(&'a self, id: &'a TaskId) -> TaskStoreFuture<'a, Option<TaskRecord>>;

    /// Lists all persisted tasks.
    fn list_tasks(&self) -> TaskStoreFuture<'_, Vec<TaskRecord>>;

    /// Deletes a task record by its ID.
    fn delete_task<'a>(&'a self, id: &'a TaskId) -> TaskStoreFuture<'a, ()>;

    /// Lists all currently in-flight (Pending, Running, Suspended) tasks.
    fn list_in_flight_tasks(&self) -> TaskStoreFuture<'_, Vec<TaskRecord>>;
}

/// Filesystem-backed atomic task store persisting to `tasks/<task_id>.json`.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct FileTaskStore {
    base_dir: PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl FileTaskStore {
    /// Creates a new `FileTaskStore` rooted at `base_dir`.
    #[must_use]
    pub fn new(base_dir: impl Into<PathBuf>) -> Self {
        Self {
            base_dir: base_dir.into(),
        }
    }

    /// Returns the base directory path.
    #[must_use]
    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    fn tasks_dir(&self) -> PathBuf {
        self.base_dir.join(DIR_TASKS)
    }

    fn task_path(&self, id: &TaskId) -> PathBuf {
        self.tasks_dir()
            .join(format!("{}.{}", id.as_str(), EXT_JSON))
    }

    async fn write_atomic(target: &Path, content: &[u8]) -> Result<(), TaskError> {
        if let Some(parent) = target.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }

        let file_stem = target
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("task");
        let temp_name = format!(
            "{file_stem}.{TMP_FILE_SUFFIX}.{}",
            fast_rands::RomuDuoJrRand::new().next()
        );
        let temp_path = match target.parent() {
            Some(parent) => parent.join(temp_name),
            None => PathBuf::from(temp_name),
        };

        {
            let mut file = tokio::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp_path)
                .await?;
            file.write_all(content).await?;
            file.sync_all().await?;
        }

        tokio::fs::rename(&temp_path, target).await?;
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl TaskStore for FileTaskStore {
    fn save_task<'a>(&'a self, record: &'a TaskRecord) -> TaskStoreFuture<'a, ()> {
        Box::pin(async move {
            let target_path = self.task_path(&record.id);
            let bytes = serde_json::to_vec_pretty(record)?;
            Self::write_atomic(&target_path, &bytes).await
        })
    }

    fn load_task<'a>(&'a self, id: &'a TaskId) -> TaskStoreFuture<'a, Option<TaskRecord>> {
        Box::pin(async move {
            let path = self.task_path(id);
            match tokio::fs::read(&path).await {
                Ok(bytes) => {
                    let record: TaskRecord = serde_json::from_slice(&bytes)?;
                    Ok(Some(record))
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(err) => Err(TaskError::Io(err)),
            }
        })
    }

    fn list_tasks(&self) -> TaskStoreFuture<'_, Vec<TaskRecord>> {
        Box::pin(async move {
            let dir = self.tasks_dir();
            let mut entries = match tokio::fs::read_dir(&dir).await {
                Ok(rd) => rd,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
                Err(err) => return Err(TaskError::Io(err)),
            };

            let mut tasks = Vec::new();
            while let Some(entry) = entries.next_entry().await? {
                let path = entry.path();
                let is_json = path.extension().and_then(|s| s.to_str()) == Some(EXT_JSON);
                let is_temp = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|name| name.contains(TMP_FILE_SUFFIX));

                if is_json && !is_temp && entry.file_type().await?.is_file() {
                    let bytes = tokio::fs::read(&path).await?;
                    match serde_json::from_slice::<TaskRecord>(&bytes) {
                        Ok(task) => tasks.push(task),
                        Err(err) => {
                            tracing::warn!(
                                path = %path.display(),
                                error = %err,
                                "failed parsing task record file; skipping"
                            );
                        }
                    }
                }
            }
            Ok(tasks)
        })
    }

    fn delete_task<'a>(&'a self, id: &'a TaskId) -> TaskStoreFuture<'a, ()> {
        Box::pin(async move {
            let path = self.task_path(id);
            match tokio::fs::remove_file(&path).await {
                Ok(()) => Ok(()),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(err) => Err(TaskError::Io(err)),
            }
        })
    }

    fn list_in_flight_tasks(&self) -> TaskStoreFuture<'_, Vec<TaskRecord>> {
        Box::pin(async move {
            let all = self.list_tasks().await?;
            Ok(all
                .into_iter()
                .filter(|t| t.status.is_in_flight())
                .collect())
        })
    }
}

/// In-memory task store for deterministic GPU-free testing.
#[derive(Debug, Clone, Default)]
pub struct MemTaskStore {
    tasks: Arc<RwLock<HashMap<TaskId, TaskRecord>>>,
}

impl MemTaskStore {
    /// Creates a new empty `MemTaskStore`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            tasks: Arc::new(RwLock::new(HashMap::new())),
        }
    }
}

impl TaskStore for MemTaskStore {
    fn save_task<'a>(&'a self, record: &'a TaskRecord) -> TaskStoreFuture<'a, ()> {
        Box::pin(async move {
            self.tasks
                .write()
                .await
                .insert(record.id.clone(), record.clone());
            Ok(())
        })
    }

    fn load_task<'a>(&'a self, id: &'a TaskId) -> TaskStoreFuture<'a, Option<TaskRecord>> {
        Box::pin(async move {
            let lock = self.tasks.read().await;
            Ok(lock.get(id).cloned())
        })
    }

    fn list_tasks(&self) -> TaskStoreFuture<'_, Vec<TaskRecord>> {
        Box::pin(async move {
            let lock = self.tasks.read().await;
            Ok(lock.values().cloned().collect())
        })
    }

    fn delete_task<'a>(&'a self, id: &'a TaskId) -> TaskStoreFuture<'a, ()> {
        Box::pin(async move {
            self.tasks.write().await.remove(id);
            Ok(())
        })
    }

    fn list_in_flight_tasks(&self) -> TaskStoreFuture<'_, Vec<TaskRecord>> {
        Box::pin(async move {
            let lock = self.tasks.read().await;
            Ok(lock
                .values()
                .filter(|t| t.status.is_in_flight())
                .cloned()
                .collect())
        })
    }
}
