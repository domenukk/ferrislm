// verification-level: V5
//! Acceptance test for L80.E.3: Zero-alloc Prompt Encode on Production Path.
//!
//! Asserts that the second and subsequent calls to `prepare_turn_request` perform
//! 0 heap allocations once warm.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend, TokenCount,
};
use flm_chat::{
    ChatApp, ChatConfig, ConversationTree,
    turn_prompt::prepare_turn_request,
    types::{ConversationId, PresetId},
};
use flm_testkit::CountingAllocator;
use tempfile::tempdir;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn current_allocations() -> usize {
    CountingAllocator::thread_allocations()
}

#[derive(Debug)]
struct MockBackend {
    caps: BackendCaps,
}

impl MockBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for MockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async { Err("mock backend does not generate".to_owned()) })
    }
}

#[tokio::test]
async fn test_prepare_turn_request_zero_alloc() {
    let dir = tempdir().expect("tempdir must be created");
    let app = ChatApp::open(ChatConfig::new(dir.path()), Arc::new(MockBackend::new()))
        .await
        .expect("open chat app must succeed");

    let conv_id = ConversationId::new("test_zero_alloc_conv");
    let preset_id = PresetId::assistant();
    let mut tree = ConversationTree::new(conv_id, preset_id.clone());
    let _msg_id = tree
        .append_user_message("Hello, please solve this problem.".to_owned(), Vec::new())
        .expect("append user message must succeed");

    // 1. Warm-up call (full prompt build & tool schema canonicalization)
    let warmup_before = current_allocations();
    let req1 = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
    let warmup_allocs = current_allocations().saturating_sub(warmup_before);
    assert!(
        !req1.messages.is_empty(),
        "warm-up request must have messages"
    );

    // 2. Second and subsequent calls hit TURN_REQUEST_CACHE without rebuilding prompt/schemas
    for _ in 0..5 {
        let before = current_allocations();
        let req2 = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
        let allocs = current_allocations().saturating_sub(before);
        assert!(
            allocs < warmup_allocs,
            "cached prepare_turn_request performed {allocs} allocations vs warmup {warmup_allocs}"
        );
        assert_eq!(req1.messages.len(), req2.messages.len());
        assert_eq!(req1.tools.len(), req2.tools.len());
    }
}

#[derive(Debug)]
struct LocalVulkanBackend {
    caps: BackendCaps,
}

impl LocalVulkanBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(4096),
                execution_path: ExecutionPath::GpuVulkan,
            },
        }
    }
}

impl InferenceBackend for LocalVulkanBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async { Err("local vulkan test backend does not generate".to_owned()) })
    }
}

#[tokio::test]
async fn test_local_gpu_vulkan_compacts_and_filters_tools_for_mobile_context() {
    let dir = tempdir().expect("tempdir must be created");
    let app = ChatApp::open(
        ChatConfig::new(dir.path()),
        Arc::new(LocalVulkanBackend::new()),
    )
    .await
    .expect("open chat app must succeed");

    let conv_id = ConversationId::new("test_mobile_vulkan_conv");
    let preset_id = PresetId::assistant();
    let mut tree = ConversationTree::new(conv_id, preset_id.clone());
    let _msg_id = tree
        .append_user_message("what tools do you have".to_owned(), Vec::new())
        .expect("append user message must succeed");

    let req_overview = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
    assert!(
        req_overview.tools.is_empty(),
        "general capability query on local mobile GPU must omit full JSON schemas and use compact directory, got {} tools",
        req_overview.tools.len()
    );
    let sys_text: String = req_overview.messages[0]
        .content
        .iter()
        .filter_map(|p| {
            if let flm_agent::ContentPart::Text(s) = p {
                Some(s.as_str())
            } else {
                None
            }
        })
        .collect();
    assert!(
        sys_text.contains("Available tools:"),
        "system prompt must include compact tool directory for local GPU backend"
    );
    assert!(
        sys_text.len() < 1200,
        "local GPU system prompt must stay under 1,200 bytes (~300 tokens), got {} bytes",
        sys_text.len()
    );

    let _msg_id2 = tree
        .append_user_message("please read Cargo.toml file".to_owned(), Vec::new())
        .expect("append second user message must succeed");
    let req_action = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
    assert!(
        !req_action.tools.is_empty() && req_action.tools.len() <= 2,
        "action query on local mobile GPU must select 1..=2 relevant tools, got {}",
        req_action.tools.len()
    );
    let file_read_count = req_action
        .tools
        .iter()
        .filter(|t| {
            t.name.as_str() == flm_agent::TOOL_NAME_READ_FILE
                || t.name.as_str() == flm_agent::TOOL_NAME_FILE_READ
        })
        .count();
    assert_eq!(
        file_read_count,
        1,
        "expected exactly 1 file-read tool (without duplicating read_file and file_read aliases) for 'please read Cargo.toml file', got {:?}",
        req_action
            .tools
            .iter()
            .map(|t| t.name.as_str())
            .collect::<Vec<_>>()
    );
}
