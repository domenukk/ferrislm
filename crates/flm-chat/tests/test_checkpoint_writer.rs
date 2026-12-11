// verification-level: V5
//! Integration tests for the generation checkpoint writer (`L69.E.1`).
//!
//! Design: `docs/design/persistence_and_resume.md` §4.2.
//! Acceptance criteria:
//! - `DurableGenerationCheckpoint` carries `partial_token_ids: Vec<u32>`.
//! - Checkpoints written every `checkpoint_stride` (16-token aligned) with `radix_kv_snapshot_id`
//!   and `fast_rands` deterministic PRNG state.
//! - `in_flight` is set in `SessionState` at turn start and cleared at `TurnCommitted`.
//! - Checkpoint exists after N tokens (e.g. 16 and 32 tokens) and is deleted upon `TurnCommitted`.
#![cfg(test)]

use std::{error::Error, sync::Arc};

use fast_rands::{Rand as _, RomuDuoJrRand};
use flm_chat::{
    CHECKPOINT_STRIDE, CheckpointContext, ConversationId, ConversationStore, ConversationTree,
    GroupCommitBuffer, PresetId, RedbTrajectoryStore, TurnId,
};

const TEST_CONV_ID: &str = "conv_ckpt_writer_001";
const TEST_TURN_ID: &str = "turn_ckpt_writer_001";
const TEST_RUN_ID: &str = "run_ckpt_writer_001";
const TEST_MODEL_ID: &str = "edge0-8b";
const TEST_RADIX_KV_SNAPSHOT_ID: &str = "snap_kv_block_042";
const TEST_INITIAL_RNG_SEED: u64 = 0xCAFE_BABE_1234_5678;
const INITIAL_USER_INPUT: &str = "Generate WebGPU subgroup matrix multiply";

const CHUNK_1_TOKENS: [u32; 10] = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010];
const CHUNK_1_TEXT: &str = "fn subgroup_matmul(";

const CHUNK_2_TOKENS: [u32; 6] = [1011, 1012, 1013, 1014, 1015, 1016];
const CHUNK_2_TEXT: &str = "a: mat4x4<f32>, ";

const CHUNK_3_TOKENS: [u32; 16] = [
    1017, 1018, 1019, 1020, 1021, 1022, 1023, 1024, 1025, 1026, 1027, 1028, 1029, 1030, 1031, 1032,
];
const CHUNK_3_TEXT: &str = "b: mat4x4<f32>) -> mat4x4<f32> { return a * b; }";

const CHUNK_4_TOKENS: [u32; 8] = [1033, 1034, 1035, 1036, 1037, 1038, 1039, 1040];
const CHUNK_4_TEXT: &str = " // done";

fn setup_tree(conv_id: &ConversationId) -> Result<ConversationTree, Box<dyn Error>> {
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
    let user_msg_id = tree.append_user_message(INITIAL_USER_INPUT.to_owned(), Vec::new())?;
    assert_ne!(user_msg_id.as_str(), "");
    Ok(tree)
}

#[tokio::test]
async fn test_checkpoint_writer_lifecycle_and_session_state() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempfile::tempdir()?;
    let store = Arc::new(RedbTrajectoryStore::open(temp_dir.path()).await?);

    let conv_id = ConversationId::new(TEST_CONV_ID);
    let turn_id = TurnId::new(TEST_TURN_ID);

    let mut tree = setup_tree(&conv_id)?;
    store.save_snapshot(&conv_id, &tree).await?;

    let context = CheckpointContext::new(
        TEST_RUN_ID,
        1,
        TEST_MODEL_ID,
        TEST_RADIX_KV_SNAPSHOT_ID,
        TEST_INITIAL_RNG_SEED,
    );
    assert_eq!(context.stride, CHECKPOINT_STRIDE);

    // Initialize GroupCommitBuffer with checkpointing enabled.
    let mut buffer = GroupCommitBuffer::new_with_checkpoints(
        conv_id.clone(),
        turn_id.clone(),
        store.clone(),
        context,
    )
    .await?;

    // Phase 1: in_flight set at turn start, no checkpoint exists yet (0 tokens generated).
    let session = store.get_session_state().await?.expect("session state");
    let in_flight = session
        .in_flight
        .expect("in_flight must be set at turn start");
    assert_eq!(in_flight.conv_id, conv_id);
    assert_eq!(in_flight.turn_id, turn_id);

    let initial_checkpoint = store.get_checkpoint(turn_id.as_str()).await?;
    assert!(initial_checkpoint.is_none(), "no checkpoint at 0 tokens");

    // Phase 2: Push chunk 1 (10 tokens). Total = 10 tokens (< 16-token stride).
    // Buffer is buffered, no checkpoint should exist.
    buffer
        .push_assistant_chunk(CHUNK_1_TOKENS.to_vec(), CHUNK_1_TEXT)
        .await?;
    let cp_after_10 = store.get_checkpoint(turn_id.as_str()).await?;
    assert!(cp_after_10.is_none(), "no checkpoint before 16 tokens");

    // Phase 3: Push chunk 2 (6 tokens). Total = 16 tokens (exact 16-token boundary).
    // Flushed and checkpoint written.
    buffer
        .push_assistant_chunk(CHUNK_2_TOKENS.to_vec(), CHUNK_2_TEXT)
        .await?;
    let cp_16 = store
        .get_checkpoint(turn_id.as_str())
        .await?
        .expect("checkpoint must exist after 16 tokens");

    assert_eq!(cp_16.run_id, TEST_RUN_ID);
    assert_eq!(cp_16.trajectory_id, TEST_CONV_ID);
    assert_eq!(cp_16.turn_index, 1);
    assert_eq!(cp_16.model_id, TEST_MODEL_ID);
    assert_eq!(cp_16.radix_kv_snapshot_id, TEST_RADIX_KV_SNAPSHOT_ID);
    assert_eq!(cp_16.committed_token_count, 16);

    let mut expected_16_tokens = Vec::new();
    expected_16_tokens.extend_from_slice(&CHUNK_1_TOKENS);
    expected_16_tokens.extend_from_slice(&CHUNK_2_TOKENS);
    assert_eq!(cp_16.partial_token_ids, expected_16_tokens);
    assert!(cp_16.rng_seed_state != 0);

    // Phase 4: Push chunk 3 (16 tokens). Total = 32 tokens (aligned to 32 tokens).
    buffer
        .push_assistant_chunk(CHUNK_3_TOKENS.to_vec(), CHUNK_3_TEXT)
        .await?;
    let cp_32 = store
        .get_checkpoint(turn_id.as_str())
        .await?
        .expect("checkpoint must exist after 32 tokens");
    assert_eq!(cp_32.committed_token_count, 32);

    let mut expected_32_tokens = expected_16_tokens.clone();
    expected_32_tokens.extend_from_slice(&CHUNK_3_TOKENS);
    assert_eq!(cp_32.partial_token_ids, expected_32_tokens);

    // Phase 5: Push chunk 4 (8 tokens). Total = 40 tokens (< 48-token boundary).
    buffer
        .push_assistant_chunk(CHUNK_4_TOKENS.to_vec(), CHUNK_4_TEXT)
        .await?;
    let cp_40 = store
        .get_checkpoint(turn_id.as_str())
        .await?
        .expect("checkpoint still exists at 32-token boundary");
    assert_eq!(cp_40.committed_token_count, 32);

    // Phase 6: Commit turn.
    // Assert checkpoint is deleted and in_flight is cleared in session state.
    let summary = buffer.commit_turn(&mut tree).await?;
    assert!(summary.deltas_before > 0);
    assert!(summary.deltas_after > 0);
    assert!(summary.deltas_before >= summary.deltas_after);

    let post_commit_cp = store.get_checkpoint(turn_id.as_str()).await?;
    assert!(
        post_commit_cp.is_none(),
        "checkpoint must be deleted upon TurnCommitted"
    );

    let post_commit_session = store.get_session_state().await?.expect("session state");
    assert!(
        post_commit_session.in_flight.is_none(),
        "in_flight must be cleared upon TurnCommitted"
    );

    Ok(())
}

#[tokio::test]
async fn test_checkpoint_fast_rands_prng_reproducibility() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempfile::tempdir()?;
    let store = Arc::new(RedbTrajectoryStore::open(temp_dir.path()).await?);

    let conv_id = ConversationId::new("conv_prng_test");
    let turn_id = TurnId::new("turn_prng_test");

    let mut tree = setup_tree(&conv_id)?;
    store.save_snapshot(&conv_id, &tree).await?;

    let initial_seed: u64 = 0x1337_D00D_BEEF_FEED;
    let mut expected_rng = RomuDuoJrRand::with_seed(initial_seed);
    let expected_first_seed = expected_rng.next();

    let context = CheckpointContext::new(
        "run_prng",
        0,
        TEST_MODEL_ID,
        TEST_RADIX_KV_SNAPSHOT_ID,
        initial_seed,
    );

    let mut buffer = GroupCommitBuffer::new_with_checkpoints(
        conv_id.clone(),
        turn_id.clone(),
        store.clone(),
        context,
    )
    .await?;

    let mut tokens_16 = Vec::with_capacity(16);
    for i in 0u32..16 {
        tokens_16.push(5000 + i);
    }
    buffer.push_assistant_chunk(tokens_16, "16 tokens").await?;

    let cp = store
        .get_checkpoint(turn_id.as_str())
        .await?
        .expect("checkpoint exists");

    assert_eq!(cp.rng_seed_state, expected_first_seed);

    let summary = buffer.commit_turn(&mut tree).await?;
    assert!(summary.deltas_after > 0);
    assert!(store.get_checkpoint(turn_id.as_str()).await?.is_none());

    Ok(())
}

#[tokio::test]
async fn test_checkpoint_interleaved_thinking_and_assistant() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempfile::tempdir()?;
    let store = Arc::new(RedbTrajectoryStore::open(temp_dir.path()).await?);

    let conv_id = ConversationId::new("conv_interleaved");
    let turn_id = TurnId::new("turn_interleaved");

    let mut tree = setup_tree(&conv_id)?;
    store.save_snapshot(&conv_id, &tree).await?;

    let context = CheckpointContext::new(
        "run_think",
        2,
        TEST_MODEL_ID,
        "snap_kv_think",
        0x5EED_5EED_0000_1111,
    );

    let mut buffer = GroupCommitBuffer::new_with_checkpoints(
        conv_id.clone(),
        turn_id.clone(),
        store.clone(),
        context,
    )
    .await?;

    // 8 thinking tokens
    let think_tokens = vec![2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008];
    buffer
        .push_thinking_chunk(think_tokens.clone(), "Analyzing shader architecture... ")
        .await?;

    // 8 assistant tokens -> exactly 16 total tokens across thinking + assistant
    let assistant_tokens = vec![3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008];
    buffer
        .push_assistant_chunk(assistant_tokens.clone(), "Use subgroupShuffleXor. ")
        .await?;

    let cp = store
        .get_checkpoint(turn_id.as_str())
        .await?
        .expect("checkpoint after 16 total tokens");

    assert_eq!(cp.committed_token_count, 16);
    assert_eq!(cp.partial_token_ids.len(), 16);
    assert_eq!(&cp.partial_token_ids[..8], &think_tokens[..]);
    assert_eq!(&cp.partial_token_ids[8..], &assistant_tokens[..]);
    assert_eq!(
        cp.partial_thinking_text,
        "Analyzing shader architecture... "
    );
    assert_eq!(cp.partial_assistant_text, "Use subgroupShuffleXor. ");

    let summary = buffer.commit_turn(&mut tree).await?;
    assert!(summary.deltas_after > 0);
    assert!(store.get_checkpoint(turn_id.as_str()).await?.is_none());
    assert!(
        store
            .get_session_state()
            .await?
            .expect("session")
            .in_flight
            .is_none()
    );

    Ok(())
}
