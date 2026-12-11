// verification-level: V5
//! Integration tests for `ConversationSearchIndex`, multi-term matching, and snippet boundary safety.
#![cfg(test)]

use std::{
    error::Error,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, GenerateFuture, GenerateRequest, GenerationHandle, InferenceBackend,
    NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, ConversationId, ConversationSearchIndex, ConversationTree,
    DEFAULT_MODEL_NAME, ModelStatus, PresetId, UserInput, search::create_bounded_snippet,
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

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(
                path = %self.path.display(),
                "failed to remove temp dir in test teardown: {e}"
            );
        }
    }
}

#[derive(Debug, Clone)]
struct MockInferenceBackend {
    caps: BackendCaps,
    responses: Arc<Mutex<Vec<Vec<TokenEvent>>>>,
}

impl MockInferenceBackend {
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
}

#[derive(Debug)]
struct MockGenerationHandle {
    events: std::vec::IntoIter<TokenEvent>,
    aborted: Arc<AtomicBool>,
}

impl GenerationHandle for MockGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted.load(Ordering::SeqCst) {
                return None;
            }
            self.events.next()
        })
    }

    fn abort(&mut self) {
        self.aborted.store(true, Ordering::SeqCst);
    }
}

impl InferenceBackend for MockInferenceBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        assert!(
            !req.messages.is_empty(),
            "GenerateRequest must contain at least one message"
        );
        let events = match self.responses.lock() {
            Ok(mut guard) => {
                if guard.is_empty() {
                    vec![
                        TokenEvent::Content(
                            "Mock response discussing GPU compute shaders.".to_owned(),
                        ),
                        TokenEvent::Finish,
                    ]
                } else {
                    guard.remove(0)
                }
            }
            Err(e) => {
                tracing::warn!("poisoned responses lock in generate: {e}");
                vec![TokenEvent::Finish]
            }
        };

        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockGenerationHandle {
                events: events.into_iter(),
                aborted: Arc::new(AtomicBool::new(false)),
            });
            Ok(handle)
        })
    }
}

fn build_populated_tree() -> Result<ConversationTree, Box<dyn Error>> {
    let conv_id = ConversationId::new("conv_search_1");
    let mut tree = ConversationTree::new(conv_id, PresetId::assistant());
    "Rust Cryptography and Memory Safety".clone_into(&mut tree.title);

    let u1 = tree.append_user_message(
        "How does ChaCha20-Poly1305 encryption ensure authenticated storage?".to_owned(),
        Vec::new(),
    )?;
    let a1 = tree.append_assistant_message(
        "ChaCha20 provides high speed stream encryption while Poly1305 computes an authentication tag."
            .to_owned(),
    )?;
    let u2 = tree.append_user_message(
        "What about AES-GCM on ARM and x86 hardware accelerators?".to_owned(),
        Vec::new(),
    )?;
    let a2 = tree.append_assistant_message(
        "AES-GCM utilizes hardware instructions like PMULL and AES-NI for hardware acceleration."
            .to_owned(),
    )?;

    assert!(tree.nodes.contains_key(&u1));
    assert!(tree.nodes.contains_key(&a1));
    assert!(tree.nodes.contains_key(&u2));
    assert!(tree.nodes.contains_key(&a2));

    Ok(tree)
}

#[test]
fn test_search_exact_and_substring() -> Result<(), Box<dyn Error>> {
    let mut index = ConversationSearchIndex::new();
    let tree = build_populated_tree()?;
    index.index_tree(&tree);

    let exact_res = index.search("ChaCha20", 10);
    assert_ne!(exact_res.len(), 0);
    assert!(exact_res.iter().any(|r| r.snippet.contains("ChaCha20")));

    let substr_res = index.search("crypt", 10);
    assert_ne!(substr_res.len(), 0);
    assert!(
        substr_res
            .iter()
            .any(|r| r.conversation_title.contains("Cryptography")
                || r.snippet.contains("encryption"))
    );

    let prefix_res = index.search("accelerat", 10);
    assert_ne!(prefix_res.len(), 0);
    assert!(
        prefix_res
            .iter()
            .any(|r| r.snippet.contains("acceleration") || r.snippet.contains("accelerators"))
    );

    Ok(())
}

#[test]
fn test_search_multi_term() -> Result<(), Box<dyn Error>> {
    let mut index = ConversationSearchIndex::new();
    let tree = build_populated_tree()?;
    index.index_tree(&tree);

    let multi_res = index.search("hardware acceleration AES", 10);
    assert_ne!(multi_res.len(), 0);

    let top_match = &multi_res[0];
    assert!(top_match.snippet.contains("hardware") || top_match.snippet.contains("AES"));
    assert!(top_match.score > 20.0);

    let single_res = index.search("hardware", 10);
    assert_ne!(single_res.len(), 0);
    assert!(top_match.score > single_res[0].score);

    Ok(())
}

#[test]
fn test_search_case_insensitive() -> Result<(), Box<dyn Error>> {
    let mut index = ConversationSearchIndex::new();
    let tree = build_populated_tree()?;
    index.index_tree(&tree);

    let res_lower = index.search("poly1305", 10);
    let res_upper = index.search("POLY1305", 10);
    let res_mixed = index.search("PoLy1305", 10);

    assert_eq!(res_lower.len(), res_upper.len());
    assert_eq!(res_lower.len(), res_mixed.len());
    assert_ne!(res_lower.len(), 0);
    assert_eq!(res_lower[0].conversation_id, res_upper[0].conversation_id);
    assert_eq!(res_lower[0].message_id, res_upper[0].message_id);

    Ok(())
}

#[test]
fn test_search_index_updates_on_mutation_and_deletion() -> Result<(), Box<dyn Error>> {
    let mut index = ConversationSearchIndex::new();
    let mut tree = build_populated_tree()?;
    index.index_tree(&tree);

    assert_ne!(index.search("ChaCha20", 10).len(), 0);
    assert_ne!(index.search("Memory", 10).len(), 0);
    assert_ne!(index.search("Safety", 10).len(), 0);

    "Quantum Safe Cryptography Protocols".clone_into(&mut tree.title);
    index.update_title(&tree.conversation_id, &tree.title);

    // Old title terms are purged from postings
    assert_eq!(index.search("Memory", 10).len(), 0);
    assert_eq!(index.search("Safety", 10).len(), 0);

    // New title terms are indexed and searchable
    let title_res = index.search("Quantum", 10);
    assert_ne!(title_res.len(), 0);
    assert_eq!(
        title_res[0].conversation_title,
        "Quantum Safe Cryptography Protocols"
    );

    let proto_res = index.search("Protocols", 10);
    assert_ne!(proto_res.len(), 0);
    assert_eq!(
        proto_res[0].conversation_title,
        "Quantum Safe Cryptography Protocols"
    );

    let u3 = tree.append_user_message(
        "Post-quantum lattice based signatures".to_owned(),
        Vec::new(),
    )?;
    assert!(tree.nodes.contains_key(&u3));
    index.index_tree(&tree);
    assert_ne!(index.search("lattice", 10).len(), 0);

    index.remove_conversation(&tree.conversation_id);
    assert_eq!(index.search("ChaCha20", 10).len(), 0);
    assert_eq!(index.search("Quantum", 10).len(), 0);
    assert_eq!(index.search("Protocols", 10).len(), 0);
    assert_eq!(index.search("lattice", 10).len(), 0);

    Ok(())
}

#[test]
fn test_search_title_update_purges_old_postings_empty_conversation() {
    let mut index = ConversationSearchIndex::new();
    let conv_id = ConversationId::new("conv_empty_title_test");
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
    "Initial Banana Title".clone_into(&mut tree.title);
    index.index_tree(&tree);

    assert_ne!(index.search("Banana", 10).len(), 0);
    assert_eq!(index.search("Apple", 10).len(), 0);

    "Updated Apple Title".clone_into(&mut tree.title);
    index.update_title(&conv_id, &tree.title);

    assert_eq!(index.search("Banana", 10).len(), 0);
    let apple_res = index.search("Apple", 10);
    assert_ne!(apple_res.len(), 0);
    assert_eq!(apple_res[0].conversation_title, "Updated Apple Title");
}

#[test]
fn test_search_snippet_boundary_safety() {
    let unicode_text = "🦀 Rust programming 🚀 with complex emoji and foreign scripts: 你好世界, Bonjour le monde, and Café au lait ☕ for breakfast.";
    let terms = vec![
        "world".to_owned(),
        "cafe".to_owned(),
        "你好".to_owned(),
        "rust".to_owned(),
    ];

    let (snippet, highlights) = create_bounded_snippet(unicode_text, "Unicode Test", &terms);
    assert_ne!(snippet, "");

    for h in &highlights {
        assert!(snippet.is_char_boundary(h.start));
        assert!(snippet.is_char_boundary(h.end));
        assert!(h.start < h.end);
        assert!(h.end <= snippet.len());
        let matched_slice = &snippet[h.start..h.end];
        assert_ne!(matched_slice, "");
    }

    let query_beginning = vec!["rust".to_owned()];
    let (s_beg, h_beg) = create_bounded_snippet(unicode_text, "Title", &query_beginning);
    assert_ne!(s_beg, "");
    assert_ne!(h_beg.len(), 0);
    assert!(s_beg.is_char_boundary(h_beg[0].start));

    let query_end = vec!["breakfast".to_owned()];
    let (s_end, h_end) = create_bounded_snippet(unicode_text, "Title", &query_end);
    assert_ne!(s_end, "");
    assert_ne!(h_end.len(), 0);
    assert!(s_end.is_char_boundary(h_end[0].end));
}

#[tokio::test]
async fn test_search_chat_app_integration() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-app-search")?;
    let config = ChatConfig::new(temp_dir.path());
    let backend = Arc::new(MockInferenceBackend::new());
    let app = ChatApp::open(config, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app
        .send(
            conv_id.clone(),
            UserInput::text("Exploring Vulkan GPU compute shaders"),
        )
        .await?;
    while let Some(event) = stream.next().await {
        if matches!(event, flm_chat::events::ChatEvent::Done { .. }) {
            break;
        }
    }

    tokio::time::sleep(Duration::from_millis(50)).await;

    let search_results = app.search("Vulkan", 10).await?;
    assert_ne!(search_results.len(), 0);
    assert_eq!(search_results[0].conversation_id, conv_id);
    assert!(
        search_results[0].snippet.contains("Vulkan")
            || search_results[0].snippet.contains("compute")
    );

    let empty_results = app.search("nonexistentterm12345xyz", 10).await?;
    assert_eq!(empty_results.len(), 0);

    app.delete_conversation(&conv_id).await?;
    let deleted_search = app.search("Vulkan", 10).await?;
    assert_eq!(deleted_search.len(), 0);

    Ok(())
}
