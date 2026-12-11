// verification-level: V5
#![forbid(unsafe_code)]
//! Tests for `ProjectWorkspace`, `PinnedDoc`, `ProjectArtifact`, and `ProjectStore` persistence.
//!
//! Verifies milestones **L27.18**, **L27.19**, and **L27.20**:
//! - `ProjectWorkspace` creation, instructions, pinned docs, and artifact galleries.
//! - `InMemoryProjectStore` and `FileProjectStore` persistence across sessions.
//! - Content-addressed attachment hashing integration.
#![cfg(test)]

use flm_chat::{
    FileProjectStore, InMemoryProjectStore, PinnedDoc, ProjectArtifact, ProjectId, ProjectStore,
    ProjectWorkspace, compute_sha256,
};
use tempfile::tempdir;

#[test]
fn test_project_id_validation_and_generation() {
    let random_id = ProjectId::generate();
    assert!(random_id.as_str().starts_with("proj-"));

    let valid_id = ProjectId::new("japan-trip-2027").unwrap();
    assert_eq!(valid_id.as_str(), "japan-trip-2027");

    let invalid_id = ProjectId::new("bad id with spaces!");
    assert!(invalid_id.is_err());
}

#[test]
fn test_project_workspace_doc_pinning_and_artifacts() {
    let mut workspace = ProjectWorkspace::new("AP Biology Study")
        .with_description("Notes, study guides, and flashcards for AP Bio exam")
        .with_persona_instructions(concat!(
            "You are ",
            "a Socratic tutor in biology. Guide step by step."
        ));

    assert_eq!(workspace.name, "AP Biology Study");
    assert_eq!(
        workspace.persona_instructions.as_deref(),
        Some(concat!(
            "You are ",
            "a Socratic tutor in biology. Guide step by step."
        ))
    );

    // Compute content-addressed SHA-256 ID for a document
    let note_content = b"# Cellular Respiration\nGlycolysis produces 2 ATP...";
    let (attach_id, hash_str) = compute_sha256(note_content);
    assert_eq!(hash_str.len(), 64);
    assert_eq!(attach_id.as_str().len(), 64);

    let doc = PinnedDoc::new(
        attach_id.clone(),
        "cellular_respiration.md",
        "text/markdown",
        note_content.len(),
    );

    workspace.pin_doc(doc);
    assert_eq!(workspace.pinned_context_docs.len(), 1);
    assert_eq!(
        workspace.pinned_context_docs[0].name,
        "cellular_respiration.md"
    );
    assert!(!workspace.pinned_context_docs[0].ai_modified);

    // Update with AI modified flag
    let modified_doc = workspace.pinned_context_docs[0]
        .clone()
        .with_ai_modified(true);
    workspace.pin_doc(modified_doc);
    assert_eq!(workspace.pinned_context_docs.len(), 1);
    assert!(workspace.pinned_context_docs[0].ai_modified);

    // Add artifact to gallery
    let artifact = ProjectArtifact::new(
        "art-bio-01",
        "Respiration Flowchart",
        "VisualDiagram",
        1,
        None,
    );
    workspace.upsert_artifact(artifact);
    assert_eq!(workspace.artifacts_gallery.len(), 1);
    assert_eq!(
        workspace.artifacts_gallery[0].title,
        "Respiration Flowchart"
    );

    // Unpin doc
    assert!(workspace.unpin_doc(&attach_id));
    assert_eq!(workspace.pinned_context_docs.len(), 0);
}

#[tokio::test]
async fn test_in_memory_project_store_crud() {
    let store = InMemoryProjectStore::new();

    let mut proj = ProjectWorkspace::new("Home Budget");
    proj.id = ProjectId::new("home-budget").unwrap();

    store.save_project(&proj).await.unwrap();

    let loaded = store.get_project(&proj.id).await.unwrap();
    assert!(loaded.is_some());
    assert_eq!(loaded.unwrap().name, "Home Budget");

    let list = store.list_projects().await.unwrap();
    assert_eq!(list.len(), 1);

    let deleted = store.delete_project(&proj.id).await.unwrap();
    assert!(deleted);

    let after_delete = store.get_project(&proj.id).await.unwrap();
    assert!(after_delete.is_none());
}

#[tokio::test]
async fn test_file_project_store_persistence_roundtrip() {
    let temp = tempdir().unwrap();
    let store_dir = temp.path().to_path_buf();

    // 1. Write project to disk
    {
        let store = FileProjectStore::new(&store_dir).await.unwrap();
        let mut proj = ProjectWorkspace::new("Japan Trip 2027");
        proj.id = ProjectId::new("japan-trip").unwrap();
        proj.persona_instructions = Some("Travel guide assistant".to_owned());

        let (attach_id, doc_hash) = compute_sha256(b"Flight confirmation: NRT -> HND");
        assert_eq!(doc_hash.len(), 64);
        assert_eq!(attach_id.as_str().len(), 64);
        proj.pin_doc(PinnedDoc::new(attach_id, "flight.txt", "text/plain", 32));

        store.save_project(&proj).await.unwrap();
    }

    // 2. Re-open store from same directory and verify data was loaded from projects.json
    {
        let store2 = FileProjectStore::new(&store_dir).await.unwrap();
        let proj_id = ProjectId::new("japan-trip").unwrap();
        let loaded = store2.get_project(&proj_id).await.unwrap();

        assert!(loaded.is_some());
        let proj = loaded.unwrap();
        assert_eq!(proj.name, "Japan Trip 2027");
        assert_eq!(
            proj.persona_instructions.as_deref(),
            Some("Travel guide assistant")
        );
        assert_eq!(proj.pinned_context_docs.len(), 1);
        assert_eq!(proj.pinned_context_docs[0].name, "flight.txt");
    }
}
