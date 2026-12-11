#![forbid(unsafe_code)]
//! General-purpose projects, grounded knowledge collections, and workspace management.
//!
//! Implements milestone **L27.18** providing [`ProjectWorkspace`] data model,
//! persona/system instructions, pinned context documents, and unified artifact galleries.

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::{collections::HashMap, fmt, ops::Deref, sync::Arc};

use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

use crate::{
    attachments::AttachmentId,
    error::ChatError,
    store::StoreFuture,
    types::{ConversationId, current_timestamp_millis_i64},
};

/// Subdirectory/file constant for project storage.
pub const FILE_PROJECTS_JSON: &str = "projects.json";

#[inline]
fn now_millis() -> i64 {
    current_timestamp_millis_i64()
}

/// Strongly typed identifier for a project workspace.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ProjectId(pub String);

impl ProjectId {
    /// Creates and validates a project identifier.
    ///
    /// # Errors
    /// Returns [`ChatError::MalformedId`] if the string is empty, longer than 128 characters,
    /// or contains characters outside `[a-zA-Z0-9_-]`.
    pub fn new(id: impl Into<String>) -> Result<Self, ChatError> {
        let s = id.into();
        if s.is_empty()
            || s.len() > 128
            || !s
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(ChatError::MalformedId {
                details: format!("invalid project ID '{s}'"),
            });
        }
        Ok(Self(s))
    }

    /// Generates a new random project identifier.
    #[must_use]
    pub fn generate() -> Self {
        Self(format!("proj-{}", uuid::Uuid::new_v4()))
    }

    /// Accesses the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for ProjectId {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl fmt::Display for ProjectId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Pinned context document attached to a project knowledge collection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedDoc {
    /// Content-addressed SHA-256 attachment ID.
    pub id: AttachmentId,
    /// Human-readable file name (e.g. `itinerary.md`, `notes.pdf`).
    pub name: String,
    /// Detected MIME media type (e.g. `text/markdown`, `application/pdf`).
    pub mime_type: String,
    /// Document payload size in bytes.
    pub size_bytes: usize,
    /// Timestamp when this document was pinned to context (milliseconds).
    pub pinned_at_ms: i64,
    /// Whether this file has been modified by the AI assistant.
    pub ai_modified: bool,
}

impl PinnedDoc {
    /// Creates a new pinned context document.
    #[must_use]
    pub fn new(
        id: AttachmentId,
        name: impl Into<String>,
        mime_type: impl Into<String>,
        size_bytes: usize,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            mime_type: mime_type.into(),
            size_bytes,
            pinned_at_ms: now_millis(),
            ai_modified: false,
        }
    }

    /// Marks the document as modified by AI.
    #[must_use]
    pub const fn with_ai_modified(mut self, modified: bool) -> Self {
        self.ai_modified = modified;
        self
    }
}

/// Project-scoped artifact reference in the artifacts gallery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectArtifact {
    /// Unique artifact identifier.
    pub id: String,
    /// Human-readable title of the artifact.
    pub title: String,
    /// Artifact taxonomy kind (`Document`, `DataSheet`, `VisualDiagram`, `StudyDeck`, `InteractiveWebApp`, `CodeSnippet`).
    pub kind: String,
    /// Active version sequence number (starts at 1).
    pub version: u32,
    /// Conversation ID where this artifact was created.
    pub conversation_id: Option<ConversationId>,
    /// Timestamp of artifact creation in milliseconds.
    pub created_at_ms: i64,
    /// Timestamp of latest modification in milliseconds.
    pub updated_at_ms: i64,
}

impl ProjectArtifact {
    /// Creates a new project artifact record.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        title: impl Into<String>,
        kind: impl Into<String>,
        version: u32,
        conversation_id: Option<ConversationId>,
    ) -> Self {
        let now = now_millis();
        Self {
            id: id.into(),
            title: title.into(),
            kind: kind.into(),
            version,
            conversation_id,
            created_at_ms: now,
            updated_at_ms: now,
        }
    }
}

/// General-purpose project workspace organizing conversations and grounded context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectWorkspace {
    /// Unique project identifier.
    pub id: ProjectId,
    /// Display name of the project (e.g. "Japan Trip 2027", "AP Biology Study").
    pub name: String,
    /// Optional project description or summary.
    pub description: Option<String>,
    /// Custom persona instructions / grounded system prompt for conversations in this project.
    pub persona_instructions: Option<String>,
    /// Pinned knowledge collection documents.
    pub pinned_context_docs: Vec<PinnedDoc>,
    /// Gallery of all artifacts produced across conversations in this project.
    pub artifacts_gallery: Vec<ProjectArtifact>,
    /// Conversation IDs belonging to this project.
    pub conversation_ids: Vec<ConversationId>,
    /// Project creation timestamp in milliseconds.
    pub created_at_ms: i64,
    /// Timestamp of latest update in milliseconds.
    pub updated_at_ms: i64,
}

impl ProjectWorkspace {
    /// Creates a new project workspace with the given name.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        let now = now_millis();
        Self {
            id: ProjectId::generate(),
            name: name.into(),
            description: None,
            persona_instructions: None,
            pinned_context_docs: Vec::new(),
            artifacts_gallery: Vec::new(),
            conversation_ids: Vec::new(),
            created_at_ms: now,
            updated_at_ms: now,
        }
    }

    /// Sets the project description.
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Sets custom persona / system instructions for this project.
    #[must_use]
    pub fn with_persona_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.persona_instructions = Some(instructions.into());
        self
    }

    /// Pins a document to the project knowledge collection.
    pub fn pin_doc(&mut self, doc: PinnedDoc) {
        if let Some(pos) = self.pinned_context_docs.iter().position(|d| d.id == doc.id) {
            if let Some(target) = self.pinned_context_docs.get_mut(pos) {
                *target = doc;
            }
        } else {
            self.pinned_context_docs.push(doc);
        }
        self.updated_at_ms = now_millis();
    }

    /// Unpins a document from the project knowledge collection.
    pub fn unpin_doc(&mut self, doc_id: &AttachmentId) -> bool {
        let initial_len = self.pinned_context_docs.len();
        self.pinned_context_docs.retain(|d| &d.id != doc_id);
        let removed = self.pinned_context_docs.len() < initial_len;
        if removed {
            self.updated_at_ms = now_millis();
        }
        removed
    }

    /// Adds or updates an artifact in the project gallery.
    pub fn upsert_artifact(&mut self, artifact: ProjectArtifact) {
        if let Some(pos) = self
            .artifacts_gallery
            .iter()
            .position(|a| a.id == artifact.id)
        {
            if let Some(target) = self.artifacts_gallery.get_mut(pos) {
                *target = artifact;
            }
        } else {
            self.artifacts_gallery.push(artifact);
        }
        self.updated_at_ms = now_millis();
    }

    /// Links a conversation to this project.
    pub fn link_conversation(&mut self, conv_id: ConversationId) {
        if !self.conversation_ids.contains(&conv_id) {
            self.conversation_ids.push(conv_id);
            self.updated_at_ms = now_millis();
        }
    }

    /// Unlinks a conversation from this project.
    pub fn unlink_conversation(&mut self, conv_id: &ConversationId) -> bool {
        let initial_len = self.conversation_ids.len();
        self.conversation_ids.retain(|c| c != conv_id);
        let removed = self.conversation_ids.len() < initial_len;
        if removed {
            self.updated_at_ms = now_millis();
        }
        removed
    }
}

/// Storage abstraction for project workspaces.
pub trait ProjectStore: Send + Sync {
    /// Loads all project workspaces.
    fn list_projects(&self) -> StoreFuture<'_, Vec<ProjectWorkspace>>;

    /// Retrieves a single project workspace by ID.
    fn get_project<'a>(&'a self, id: &'a ProjectId) -> StoreFuture<'a, Option<ProjectWorkspace>>;

    /// Saves or updates a project workspace.
    fn save_project<'a>(&'a self, project: &'a ProjectWorkspace) -> StoreFuture<'a, ()>;

    /// Deletes a project workspace by ID.
    fn delete_project<'a>(&'a self, id: &'a ProjectId) -> StoreFuture<'a, bool>;
}

/// In-memory project store for volatile testing and Anonymous Mode.
#[derive(Debug, Default, Clone)]
pub struct InMemoryProjectStore {
    projects: Arc<RwLock<HashMap<ProjectId, ProjectWorkspace>>>,
}

impl InMemoryProjectStore {
    /// Creates a new empty `InMemoryProjectStore`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            projects: Arc::new(RwLock::new(HashMap::new())),
        }
    }
}

impl ProjectStore for InMemoryProjectStore {
    fn list_projects(&self) -> StoreFuture<'_, Vec<ProjectWorkspace>> {
        Box::pin(async move {
            let mut list: Vec<ProjectWorkspace> = {
                let guard = self.projects.read().await;
                guard.values().cloned().collect()
            };
            list.sort_by_key(|b| std::cmp::Reverse(b.updated_at_ms));
            Ok(list)
        })
    }

    fn get_project<'a>(&'a self, id: &'a ProjectId) -> StoreFuture<'a, Option<ProjectWorkspace>> {
        Box::pin(async move {
            let guard = self.projects.read().await;
            Ok(guard.get(id).cloned())
        })
    }

    fn save_project<'a>(&'a self, project: &'a ProjectWorkspace) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            self.projects
                .write()
                .await
                .insert(project.id.clone(), project.clone());
            Ok(())
        })
    }

    fn delete_project<'a>(&'a self, id: &'a ProjectId) -> StoreFuture<'a, bool> {
        Box::pin(async move { Ok(self.projects.write().await.remove(id).is_some()) })
    }
}

/// File-backed persistent project store using `projects.json`.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct FileProjectStore {
    file_path: PathBuf,
    cache: Arc<RwLock<HashMap<ProjectId, ProjectWorkspace>>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl FileProjectStore {
    /// Creates a new `FileProjectStore` in the specified directory.
    ///
    /// # Errors
    /// Returns an error if the directory creation or file loading fails.
    pub async fn new(store_dir: impl Into<PathBuf>) -> Result<Self, ChatError> {
        let dir: PathBuf = store_dir.into();
        tokio::fs::create_dir_all(&dir).await?;

        let file_path = dir.join(FILE_PROJECTS_JSON);
        let store = Self {
            file_path,
            cache: Arc::new(RwLock::new(HashMap::new())),
        };
        store.load_from_disk().await?;
        Ok(store)
    }

    async fn load_from_disk(&self) -> Result<(), ChatError> {
        if !tokio::fs::try_exists(&self.file_path).await? {
            return Ok(());
        }

        let bytes = tokio::fs::read(&self.file_path).await?;
        if bytes.is_empty() {
            return Ok(());
        }

        let projects: Vec<ProjectWorkspace> = serde_json::from_slice(&bytes)?;
        {
            let mut cache = self.cache.write().await;
            for proj in projects {
                cache.insert(proj.id.clone(), proj);
            }
        }
        Ok(())
    }

    async fn persist_to_disk(&self) -> Result<(), ChatError> {
        let projects: Vec<ProjectWorkspace> = {
            let guard = self.cache.read().await;
            guard.values().cloned().collect()
        };

        let json_bytes = serde_json::to_vec_pretty(&projects)?;
        crate::store::atomic_write_file(&self.file_path, &json_bytes).await
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ProjectStore for FileProjectStore {
    fn list_projects(&self) -> StoreFuture<'_, Vec<ProjectWorkspace>> {
        Box::pin(async move {
            let mut list: Vec<ProjectWorkspace> = {
                let guard = self.cache.read().await;
                guard.values().cloned().collect()
            };
            list.sort_by_key(|b| std::cmp::Reverse(b.updated_at_ms));
            Ok(list)
        })
    }

    fn get_project<'a>(&'a self, id: &'a ProjectId) -> StoreFuture<'a, Option<ProjectWorkspace>> {
        Box::pin(async move {
            let guard = self.cache.read().await;
            Ok(guard.get(id).cloned())
        })
    }

    fn save_project<'a>(&'a self, project: &'a ProjectWorkspace) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            {
                let mut guard = self.cache.write().await;
                guard.insert(project.id.clone(), project.clone());
            }
            self.persist_to_disk().await
        })
    }

    fn delete_project<'a>(&'a self, id: &'a ProjectId) -> StoreFuture<'a, bool> {
        Box::pin(async move {
            let removed = {
                let mut guard = self.cache.write().await;
                guard.remove(id).is_some()
            };
            if removed {
                self.persist_to_disk().await?;
            }
            Ok(removed)
        })
    }
}
