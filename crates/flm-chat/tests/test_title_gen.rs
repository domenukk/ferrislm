// verification-level: V5
//! Integration tests for auto-title generation, prompt templates, sanitization, and background tasks.
#![cfg(test)]

use std::{
    error::Error,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_agent::{
    BackendCaps, GenerateFuture, GenerateRequest, InferenceBackend, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, ConversationId, ConversationTree, DEFAULT_CONVERSATION_TITLE,
    DEFAULT_MODEL_NAME, MAX_TITLE_CHARS, MAX_TITLE_WORDS, ModelStatus, PresetId, UserInput,
    background_title_gen_allowed, build_title_prompt, execute_title_gen, sanitize_title,
    should_generate_title,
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
struct MockTitleBackend {
    caps: BackendCaps,
    turn_response: String,
    title_response: String,
    title_prompts_received: Arc<Mutex<Vec<String>>>,
}

impl MockTitleBackend {
    fn new(turn_response: impl Into<String>, title_response: impl Into<String>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
            turn_response: turn_response.into(),
            title_response: title_response.into(),
            title_prompts_received: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl InferenceBackend for MockTitleBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let text_content = req.messages.first().and_then(|m| m.content.first()).map_or(
            String::new(),
            |p| match p {
                flm_agent::ContentPart::Text(t) => t.clone(),
                _ => String::new(),
            },
        );

        let is_title = text_content.contains("<user_message>") || text_content.contains("Title:");
        if is_title {
            match self.title_prompts_received.lock() {
                Ok(mut guard) => guard.push(text_content),
                Err(e) => tracing::warn!("poisoned title_prompts lock: {e}"),
            }
            let title_text = self.title_response.clone();
            return Box::pin(async move {
                let handle: Box<dyn flm_agent::GenerationHandle> = Box::new(SimpleMockHandle {
                    events: vec![TokenEvent::Content(title_text), TokenEvent::Finish].into_iter(),
                });
                Ok(handle)
            });
        }

        let resp_text = self.turn_response.clone();
        Box::pin(async move {
            let handle: Box<dyn flm_agent::GenerationHandle> = Box::new(SimpleMockHandle {
                events: vec![TokenEvent::Content(resp_text), TokenEvent::Finish].into_iter(),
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
fn test_sanitize_title_cleanups_and_bounds() {
    assert_eq!(sanitize_title(""), None);
    assert_eq!(sanitize_title("   \n\t "), None);
    assert_eq!(sanitize_title(DEFAULT_CONVERSATION_TITLE), None);

    // Strips quotes, markdown headers, labels, and punctuation
    assert_eq!(
        sanitize_title("\"Title: Rust Programming Guide.\"").as_deref(),
        Some("Rust Programming Guide")
    );
    assert_eq!(
        sanitize_title("`Subject: Quantum Computing 101!`").as_deref(),
        Some("Quantum Computing 101")
    );
    assert_eq!(
        sanitize_title("# Database Query Optimization").as_deref(),
        Some("Database Query Optimization")
    );

    // Caps word count to MAX_TITLE_WORDS (6)
    let long_title = "one two three four five six seven eight nine ten";
    let sanitized_long = sanitize_title(long_title);
    assert_eq!(
        sanitized_long.as_deref(),
        Some("one two three four five six")
    );
    if let Some(s) = sanitized_long {
        assert!(s.split_whitespace().count() <= MAX_TITLE_WORDS);
        assert!(s.len() <= MAX_TITLE_CHARS);
    }
}

#[test]
fn test_build_title_prompt_formatting() {
    let user_msg = "How do I implement RAII in C++?";
    let asst_msg = "RAII binds resource management to object lifetime.";
    let prompt = build_title_prompt(user_msg, asst_msg);

    assert!(prompt.contains("<user_message>"));
    assert!(prompt.contains("How do I implement RAII in C++?"));
    assert!(prompt.contains("<assistant_message>"));
    assert!(prompt.contains("RAII binds resource management to object lifetime."));
    assert!(prompt.ends_with("Title:"));
}

#[test]
fn test_should_generate_title_conditions() -> Result<(), Box<dyn Error>> {
    let conv_id = ConversationId::new("title_check");
    let mut tree = ConversationTree::new(conv_id, PresetId::assistant());

    // Initially empty: should not generate
    assert!(!should_generate_title(&tree));

    // User message only: should not generate yet
    let u_node = tree.append_user_message("Hello".to_owned(), Vec::new())?;
    assert_ne!(u_node.as_str(), "");
    assert!(!should_generate_title(&tree));

    // Assistant response added: now should generate
    let a_node = tree.append_assistant_message("Hi there!".to_owned())?;
    assert_ne!(a_node.as_str(), "");
    assert!(should_generate_title(&tree));

    // Custom title set: should no longer generate
    tree.title = "Custom User Title".to_owned();
    assert!(!should_generate_title(&tree));
    Ok(())
}

#[tokio::test]
async fn test_execute_title_gen_backend_call() -> Result<(), Box<dyn Error>> {
    let backend: Arc<dyn InferenceBackend> = Arc::new(MockTitleBackend::new(
        "Assistant answer",
        "\"Synthesized Conversation Title.\"",
    ));

    let conv_id = ConversationId::new("conv_title_test");
    let title = execute_title_gen(
        &backend,
        &conv_id,
        "Explain binary search",
        "Binary search is O(log n)",
    )
    .await?;
    assert_eq!(title, "Synthesized Conversation Title");
    Ok(())
}

#[tokio::test]
async fn test_chat_app_end_to_end_background_title_generation() -> Result<(), Box<dyn Error>> {
    let temp = TempDir::new("flm-chat-autotitle")?;
    let backend = Arc::new(MockTitleBackend::new(
        "Rust is a systems programming language.",
        "\"Rust Language Overview\"",
    ));
    let cfg = ChatConfig::new(temp.path());
    let app = ChatApp::open(cfg, backend.clone()).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let conv_id = app.create(PresetId::assistant()).await?;
    let initial_tree = app.get_conversation(&conv_id).await?;
    assert_eq!(initial_tree.title, DEFAULT_CONVERSATION_TITLE);

    let mut stream = app
        .send(conv_id.clone(), UserInput::text("What is Rust?"))
        .await?;
    while let Some(ev) = stream.next().await {
        assert_ne!(ev.event_type(), "");
    }

    // Wait for the background title gen task to complete and write to store
    let mut updated_title = String::new();
    for _ in 0..20 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        let tree = app.get_conversation(&conv_id).await?;
        if tree.title == "Rust Language Overview" {
            updated_title = tree.title;
            break;
        }
    }

    assert_eq!(updated_title, "Rust Language Overview");

    let list = app.conversations(flm_chat::Page::default()).await?;
    let listed = list
        .iter()
        .find(|c| c.id == conv_id)
        .ok_or("conversation not in list")?;
    assert_eq!(listed.title, "Rust Language Overview");

    let prompt_text = {
        let guard = backend
            .title_prompts_received
            .lock()
            .map_err(|e| e.to_string())?;
        assert_eq!(guard.len(), 1);
        guard.first().cloned().ok_or("no prompt received")?
    };
    assert!(prompt_text.contains("What is Rust?"));
    Ok(())
}

#[test]
fn test_background_title_gen_allowed_everywhere_except_mobile_streamed_weights() {
    assert!(background_title_gen_allowed(false, None));
    assert!(background_title_gen_allowed(false, Some(false)));
    assert!(
        background_title_gen_allowed(false, Some(true)),
        "desktop and server models that stream weights keep LLM titles"
    );
    assert!(background_title_gen_allowed(true, None));
    assert!(
        background_title_gen_allowed(true, Some(false)),
        "resident models on mobile keep LLM titles"
    );
    assert!(
        !background_title_gen_allowed(true, Some(true)),
        "mobile models streaming weights from storage keep the instant title"
    );
}
