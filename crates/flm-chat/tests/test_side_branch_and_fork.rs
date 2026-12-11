// verification-level: V5
//! Acceptance test suite for `/branch [name]`, `/side [prompt]`, and `/fork [prompt]`.
//!
//! Verifies that:
//! 1. `/branch [name]` forks a new `BranchId` at the current cursor within the active
//!    `ConversationTree`, preserving all ancestor messages and allowing divergent replies.
//! 2. `/side [prompt]` and `/fork [prompt]` mint a new `ConversationId` cloned up to the
//!    current cursor, record `parent_conversation_id` and `forked_from_conversation_id`,
//!    and pin the shared prefix blocks via `RadixKvCache::fork_snapshot` so the forked
//!    conversation starts with a warm KV cache.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{ChatApp, ChatConfig, slash_commands::SlashCommandOutcome, types::PresetId};
use tempfile::tempdir;

const MOCK_CONTEXT_LENGTH: u32 = 4096;

const MSG_TURN_1_USER: &str = "Design the zero-copy tensor arena in crates/flm-common.";
const MSG_TURN_1_ASSISTANT: &str = "We will align every slab allocation to 256 bytes for TMA.";
const MSG_BRANCH_USER: &str = "What if we use 512-byte alignment for Hopper cluster multicast?";

const CMD_BRANCH_NAMED: &str = "/branch hopper-512";
const EXPECTED_BRANCH_NAME: &str = "hopper-512";
const CMD_SIDE_WITH_PROMPT: &str = "/side benchmark slab allocator fragmentation";
const EXPECTED_SIDE_PROMPT: &str = "benchmark slab allocator fragmentation";
const CMD_FORK_WITH_PROMPT: &str = "/fork test multi-device peer-to-peer DMA";
const EXPECTED_FORK_PROMPT: &str = "test multi-device peer-to-peer DMA";

const EXPECTED_ANCESTOR_COUNT: usize = 2;
const EXPECTED_POST_PROMPT_COUNT: usize = 3;
const EXPECTED_REPREFILLED_TOKENS: usize = 0;

#[derive(Debug)]
struct SimpleMockHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for SimpleMockHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct BranchForkBackend {
    caps: BackendCaps,
}

impl BranchForkBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(MOCK_CONTEXT_LENGTH),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for BranchForkBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let events = vec![
            TokenEvent::Content(MSG_TURN_1_ASSISTANT.to_owned()),
            TokenEvent::Finish,
        ];
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(SimpleMockHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

async fn create_seeded_app() -> (ChatApp, flm_chat::types::ConversationId, tempfile::TempDir) {
    let dir = tempdir().expect("tempdir created");
    let backend = Arc::new(BranchForkBackend::new());
    let app = ChatApp::open(ChatConfig::new(dir.path()), backend)
        .await
        .expect("chat app opened");

    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    let mut tree = app
        .get_conversation(&conv_id)
        .await
        .expect("conversation loaded");
    let _u1 = tree
        .append_user_message(MSG_TURN_1_USER.to_owned(), Vec::new())
        .expect("user message appended");
    let _a1 = tree
        .append_assistant_message(MSG_TURN_1_ASSISTANT.to_owned())
        .expect("assistant message appended");
    app.save_tree(&conv_id, tree, Vec::new())
        .await
        .expect("tree saved");

    (app, conv_id, dir)
}

#[tokio::test]
async fn branch_creates_named_branch_at_current_cursor() {
    let (app, conv_id, _dir) = create_seeded_app().await;

    let outcome = app
        .execute_slash_command(&conv_id, CMD_BRANCH_NAMED)
        .await
        .expect("/branch executed");

    let new_branch_id = match outcome {
        SlashCommandOutcome::Branched {
            branch_id,
            branch_name,
            reused_prefix_tokens,
        } => {
            assert_eq!(branch_name, EXPECTED_BRANCH_NAME);
            assert!(reused_prefix_tokens > 0);
            branch_id
        }
        other => panic!("expected SlashCommandOutcome::Branched, got {other:?}"),
    };

    let mut tree = app
        .get_conversation(&conv_id)
        .await
        .expect("conversation loaded");
    assert_eq!(tree.active_messages().len(), EXPECTED_ANCESTOR_COUNT);
    assert_eq!(
        tree.named_branches
            .get(EXPECTED_BRANCH_NAME)
            .map(|(b, _)| b.as_str()),
        Some(new_branch_id.as_str())
    );

    // Appending on the new branch uses the forked BranchId while preserving ancestor history.
    let child_id = tree
        .append_user_message(MSG_BRANCH_USER.to_owned(), Vec::new())
        .expect("branch user message appended");
    let child_node = tree.nodes.get(&child_id).expect("child node exists");
    assert_eq!(child_node.branch_id.as_str(), new_branch_id.as_str());
    assert_eq!(tree.active_messages().len(), EXPECTED_POST_PROMPT_COUNT);
}

#[tokio::test]
async fn side_and_fork_mint_linked_conversations_with_warm_radix_kv_prefix() {
    let (app, parent_conv_id, _dir) = create_seeded_app().await;

    // 1. Test `/side <prompt>`
    let side_outcome = app
        .execute_slash_command(&parent_conv_id, CMD_SIDE_WITH_PROMPT)
        .await
        .expect("/side executed");

    let side_conv_id = match side_outcome {
        SlashCommandOutcome::SideOpened {
            child_conversation_id,
            parent_conversation_id,
            reused_prefix_tokens,
            initial_prompt,
        } => {
            assert_eq!(parent_conversation_id, parent_conv_id);
            assert_ne!(child_conversation_id, parent_conv_id);
            assert!(
                reused_prefix_tokens > 0,
                "reused_prefix_tokens must be pinned in RadixKvCache"
            );
            assert_eq!(initial_prompt.as_deref(), Some(EXPECTED_SIDE_PROMPT));
            child_conversation_id
        }
        other => panic!("expected SlashCommandOutcome::SideOpened, got {other:?}"),
    };

    let side_tree = app
        .get_conversation(&side_conv_id)
        .await
        .expect("side tree loaded");
    assert_eq!(
        side_tree.parent_conversation_id.as_ref(),
        Some(&parent_conv_id)
    );
    assert_eq!(
        side_tree.forked_from_conversation_id.as_ref(),
        Some(&parent_conv_id)
    );
    assert!(side_tree.shared_kv_prefix_tokens.unwrap_or(0) > 0);
    assert_eq!(
        side_tree.active_messages().len(),
        EXPECTED_POST_PROMPT_COUNT,
        "/side tree should contain cloned ancestor messages plus initial prompt"
    );

    // Parent conversation must remain untouched at 2 messages.
    let parent_tree = app
        .get_conversation(&parent_conv_id)
        .await
        .expect("parent tree loaded");
    assert_eq!(parent_tree.active_messages().len(), EXPECTED_ANCESTOR_COUNT);

    // 2. Test `/fork <prompt>`
    let fork_outcome = app
        .execute_slash_command(&parent_conv_id, CMD_FORK_WITH_PROMPT)
        .await
        .expect("/fork executed");

    let fork_conv_id = match fork_outcome {
        SlashCommandOutcome::Forked {
            forked_conversation_id,
            source_conversation_id,
            reused_prefix_tokens,
            initial_prompt,
        } => {
            assert_eq!(source_conversation_id, parent_conv_id);
            assert_ne!(forked_conversation_id, parent_conv_id);
            assert_ne!(forked_conversation_id, side_conv_id);
            assert!(reused_prefix_tokens > 0);
            assert_eq!(initial_prompt.as_deref(), Some(EXPECTED_FORK_PROMPT));
            forked_conversation_id
        }
        other => panic!("expected SlashCommandOutcome::Forked, got {other:?}"),
    };

    let (fork_reused, fork_reprefilled) = app
        .evaluate_conversation_kv_prefix(&parent_conv_id)
        .await
        .expect("parent KV cache exists");
    assert!(fork_reused > 0);
    assert_eq!(
        fork_reprefilled, EXPECTED_REPREFILLED_TOKENS,
        "parent and forked prefix blocks must remain 100% warm in RadixKvCache"
    );
    let fork_tree = app
        .get_conversation(&fork_conv_id)
        .await
        .expect("fork tree loaded");
    assert!(fork_tree.shared_kv_prefix_tokens.unwrap_or(0) > 0);
}
