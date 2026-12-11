// verification-level: V5
//! Integration tests for content-addressed attachments, `MIME` detection, refcounts, and `GC`.
#![cfg(test)]

use std::{
    collections::HashSet,
    error::Error,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use flm_agent::{
    BackendCaps, GenerateFuture, GenerateRequest, InferenceBackend, TokenCount, TokenEvent,
};
use flm_chat::{
    AttachmentId, AttachmentRef, AttachmentStore, ChatApp, ChatConfig, ChatError, ConversationTree,
    DEFAULT_MAX_ATTACHMENT_BYTES, DEFAULT_MODEL_NAME, GcReport, ModelStatus, PresetId, UserInput,
    calculate_attachment_refcounts, compute_sha256, detect_mime,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(path = %self.path.display(), "failed to remove temp dir: {e}");
        }
    }
}

#[derive(Debug, Clone)]
struct SimpleMockBackend {
    caps: BackendCaps,
    responses: Arc<Mutex<Vec<Vec<TokenEvent>>>>,
}

impl SimpleMockBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
            responses: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn push_response(&self, events: Vec<TokenEvent>) {
        match self.responses.lock() {
            Ok(mut guard) => guard.push(events),
            Err(e) => tracing::warn!("poisoned responses lock in push_response: {e}"),
        }
    }
}

impl InferenceBackend for SimpleMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        assert!(
            !req.messages.is_empty(),
            "request messages should not be empty"
        );
        let events = match self.responses.lock() {
            Ok(mut guard) => {
                if guard.is_empty() {
                    vec![
                        TokenEvent::Content("Mock reply".to_owned()),
                        TokenEvent::Finish,
                    ]
                } else {
                    guard.remove(0)
                }
            }
            Err(e) => {
                tracing::warn!("poisoned responses in mock backend: {e}");
                vec![TokenEvent::Finish]
            }
        };

        Box::pin(async move {
            let handle: Box<dyn flm_agent::GenerationHandle> = Box::new(SimpleMockHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct SimpleMockHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl flm_agent::GenerationHandle for SimpleMockHandle {
    fn next_event(&mut self) -> flm_agent::NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

#[test]
fn test_mime_detection_various_types() {
    let png_header = b"\x89PNG\r\n\x1a\nSome PNG data";
    assert_eq!(detect_mime(png_header, "image.unknown"), "image/png");

    let jpeg_header = b"\xFF\xD8\xFF\xE0Some JPEG data";
    assert_eq!(detect_mime(jpeg_header, "photo.dat"), "image/jpeg");

    let gif_header = b"GIF89a\x01\x00\x01\x00";
    assert_eq!(detect_mime(gif_header, "anim.bin"), "image/gif");

    let pdf_header = b"%PDF-1.7 header";
    assert_eq!(detect_mime(pdf_header, "doc.bin"), "application/pdf");

    let text_data = b"fn main() { println!(\"Hello\"); }";
    assert_eq!(detect_mime(text_data, "main.rs"), "text/x-rust");
    assert_eq!(detect_mime(text_data, "script.py"), "text/x-python");
    assert_eq!(detect_mime(text_data, "notes.md"), "text/markdown");
    assert_eq!(detect_mime(text_data, "data.csv"), "text/csv");
    assert_eq!(detect_mime(text_data, "index.html"), "text/html");
    assert_eq!(
        detect_mime(b"{\"key\": 42}", "config.json"),
        "application/json"
    );

    let random_binary = &[0x00, 0x11, 0x22, 0x33, 0xFF, 0xFE, 0x00, 0x01];
    assert_eq!(
        detect_mime(random_binary, "blob.bin"),
        "application/octet-stream"
    );
}

#[test]
fn test_sha256_hashing_and_identifier_validation() -> Result<(), Box<dyn Error>> {
    let data = b"Hello, Flm attachments!";
    let (id, hex) = compute_sha256(data);
    assert_eq!(id.as_str(), hex);
    assert_eq!(hex.len(), 64);

    let parsed_id = AttachmentId::new(&hex)?;
    assert_eq!(parsed_id, id);

    let invalid = AttachmentId::new("short_hash");
    assert!(matches!(invalid, Err(ChatError::MalformedId { .. })));

    let uppercase = AttachmentId::new(hex.to_ascii_uppercase())?;
    assert_eq!(uppercase.as_str(), hex.to_ascii_lowercase());
    Ok(())
}

#[tokio::test]
async fn test_attachment_store_deduplication_and_size_caps() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-att-test-caps")?;
    let max_size = 1024; // 1 KiB
    let store = AttachmentStore::new(temp_dir.path(), max_size);

    let small_data = b"Small attachment text payload";
    let att_ref1 = store.store("notes.txt", small_data, None).await?;
    assert_eq!(att_ref1.name, "notes.txt");
    assert_eq!(att_ref1.mime_type, "text/plain");
    assert_eq!(att_ref1.size_bytes, small_data.len() as u64);

    // Storing duplicate data should succeed and return identical hash
    let att_ref2 = store.store("duplicate_notes.txt", small_data, None).await?;
    assert_eq!(att_ref1.hash, att_ref2.hash);

    let read_bytes = store.read(&att_ref1.hash).await?;
    assert_eq!(read_bytes, small_data);

    let exists = store.exists(&att_ref1.hash).await;
    assert!(exists);

    // Storing payload exceeding max_bytes must return AttachmentTooLarge error
    let large_data = vec![0xAB; max_size + 1];
    let err = store.store("large.bin", &large_data, None).await;
    assert!(matches!(err, Err(ChatError::AttachmentTooLarge { .. })));

    // Reading missing hash returns AttachmentNotFound
    let missing_hash = "0000000000000000000000000000000000000000000000000000000000000000";
    let not_found_err = store.read(missing_hash).await;
    assert!(matches!(
        not_found_err,
        Err(ChatError::AttachmentNotFound { .. })
    ));
    Ok(())
}

#[tokio::test]
async fn test_refcounts_and_garbage_collection() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-att-test-gc")?;
    let store = AttachmentStore::new(temp_dir.path(), DEFAULT_MAX_ATTACHMENT_BYTES);

    let data1 = b"Attachment payload 1";
    let data2 = b"Attachment payload 2";
    let data3 = b"Attachment payload 3 (orphaned)";

    let att1 = store.store("file1.txt", data1, None).await?;
    let att2 = store.store("file2.txt", data2, None).await?;
    let att3 = store.store("file3.txt", data3, None).await?;

    let conv1_id = flm_chat::ConversationId::new("conv_gc_1");
    let mut tree1 = ConversationTree::new(conv1_id, PresetId::assistant());
    let node1_id = tree1.append_user_message(
        "Prompt with att1 and att2".to_owned(),
        vec![att1.clone(), att2.clone()],
    )?;
    assert_ne!(node1_id.as_str(), "");

    let conv2_id = flm_chat::ConversationId::new("conv_gc_2");
    let mut tree2 = ConversationTree::new(conv2_id, PresetId::assistant());
    let node2_id =
        tree2.append_user_message("Prompt with att1 only".to_owned(), vec![att1.clone()])?;
    assert_ne!(node2_id.as_str(), "");

    let all_trees = vec![tree1, tree2];
    let refcounts = calculate_attachment_refcounts(&all_trees);

    assert_eq!(refcounts.get(&att1.hash), Some(&2));
    assert_eq!(refcounts.get(&att2.hash), Some(&1));
    assert_eq!(refcounts.get(&att3.hash), None);

    let active_hashes: HashSet<String> = refcounts.keys().cloned().collect();
    let report: GcReport = store.gc_unreferenced_attachments(&active_hashes).await?;

    assert_eq!(report.scanned_blobs, 3);
    assert_eq!(report.deleted_blobs, 1);
    assert_eq!(report.freed_bytes, data3.len() as u64);

    assert!(store.exists(&att1.hash).await);
    assert!(store.exists(&att2.hash).await);
    assert!(!store.exists(&att3.hash).await);
    Ok(())
}

#[tokio::test]
async fn test_chat_app_attachment_lifecycle_and_delete_gc() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-att-lifecycle")?;
    let backend = Arc::new(SimpleMockBackend::new());
    backend.push_response(vec![
        TokenEvent::Content("I see your attachment.".to_owned()),
        TokenEvent::Finish,
    ]);

    let cfg = ChatConfig::new(temp_dir.path());
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let sample_data = b"Hello from uploaded file".to_vec();
    let att_ref: AttachmentRef = app
        .save_attachment("test.txt".to_owned(), sample_data.clone(), None)
        .await?;
    assert_eq!(att_ref.name, "test.txt");

    let loaded = app.load_attachment(&att_ref.hash).await?;
    assert_eq!(loaded, sample_data);

    let conv_id = app.create(PresetId::assistant()).await?;
    let input = UserInput::with_attachments("Please analyze this", vec![att_ref.clone()]);
    let mut stream = app.send(conv_id.clone(), input).await?;
    while let Some(ev) = stream.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let tree = app.get_conversation(&conv_id).await?;
    assert!(tree.referenced_attachment_hashes().contains(&att_ref.hash));

    // Deleting the conversation should trigger GC and delete the orphaned blob
    app.delete_conversation(&conv_id).await?;

    let gc_rep = app.gc_attachments().await?;
    assert_eq!(gc_rep.deleted_blobs, 0); // Already cleaned up during delete_conversation
    let missing_res = app.load_attachment(&att_ref.hash).await;
    assert!(matches!(
        missing_res,
        Err(ChatError::AttachmentNotFound { .. })
    ));
    Ok(())
}

#[tokio::test]
async fn test_attachment_gc_aborts_on_corrupt_conversation_load() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-att-corrupt-gc")?;
    let backend = Arc::new(SimpleMockBackend::new());
    let cfg = ChatConfig::new(temp_dir.path());
    let app = ChatApp::open(cfg, backend.clone()).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let sample_data = b"Live payload that must not be deleted".to_vec();
    let att_ref = app
        .save_attachment("live.txt".to_owned(), sample_data.clone(), None)
        .await?;

    let conv_id = app.create(PresetId::assistant()).await?;
    drop(app);
    let db_path = temp_dir.path().join(flm_chat::FILE_TRAJECTORIES_REDB);
    let mut opened_db = None;
    for _ in 0..40 {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        match redb::Database::open(&db_path) {
            Ok(db) => {
                opened_db = Some(db);
                break;
            }
            Err(redb::DatabaseError::DatabaseAlreadyOpen) => {}
            Err(err) => return Err(err.into()),
        }
    }
    let db = opened_db.ok_or_else(|| {
        Box::<dyn Error>::from(std::io::Error::other("database was not released in time"))
    })?;
    let write_txn = db.begin_write()?;
    {
        let mut table =
            write_txn.open_table(redb::TableDefinition::<&str, &[u8]>::new("snapshots"))?;
        let removed = table.remove(conv_id.as_str())?;
        assert!(removed.is_some());
    }
    write_txn.commit()?;
    drop(db);

    let app = ChatApp::open(ChatConfig::new(temp_dir.path()), backend).await?;

    // GC should abort with an error rather than proceeding and deleting the live attachment
    let gc_res = app.gc_attachments().await;
    assert!(matches!(
        gc_res,
        Err(ChatError::ConversationNotFound { .. })
    ));

    // Verify the attachment was NOT deleted
    let loaded = app.load_attachment(&att_ref.hash).await?;
    assert_eq!(loaded, sample_data);
    Ok(())
}
