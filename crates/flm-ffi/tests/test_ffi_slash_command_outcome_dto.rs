// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for structured `SlashCommandOutcome` FFI endpoint and tagged union DTO (`L83.H.2`).
#![cfg(test)]

use std::error::Error;

use flm_ffi::{
    api::{
        app::init_app,
        chat::{execute_slash_command, execute_slash_command_json},
        conversation::create_conversation,
        dto::{AppConfig, SlashCommandOutcome},
    },
    reset_app,
};

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn create_test_config(temp_dir: &tempfile::TempDir) -> AppConfig {
    let models_dir = temp_dir.path().join("models");
    let gemma_dir = models_dir.join("gemma-4-e4b");
    std::fs::create_dir_all(&gemma_dir).expect("create temp gemma-4-e4b dir");
    std::fs::write(
        gemma_dir.join("config.json"),
        r#"{"model_type":"gemma4","max_position_embeddings":8192}"#,
    )
    .expect("write config.json");
    std::fs::write(gemma_dir.join("model.safetensors"), vec![0u8; 64])
        .expect("write model.safetensors");
    AppConfig {
        store_dir: temp_dir.path().to_string_lossy().to_string(),
        models_dir: Some(models_dir.to_string_lossy().to_string()),
        max_conversations: Some(50),
        snapshot_interval_turns: Some(5),
        default_preset: Some("assistant".to_owned()),
        max_turn_tokens: Some(2048),
        max_attachment_bytes: Some(1024 * 1024),
        auto_title: Some(false),
    }
}

#[test]
fn every_slash_command_outcome_variant_roundtrips_json_and_from_chat_outcome()
-> Result<(), Box<dyn Error>> {
    let variants = vec![
        SlashCommandOutcome::from(flm_chat::SlashCommandOutcome::SideOpened {
            child_conversation_id: flm_chat::ConversationId::new("conv_side_1"),
            parent_conversation_id: flm_chat::ConversationId::new("conv_parent_1"),
            reused_prefix_tokens: 128,
            initial_prompt: Some("check parser".to_owned()),
        }),
        SlashCommandOutcome::from(flm_chat::SlashCommandOutcome::BtwAnswer {
            question: "what is kv block size?".to_owned(),
            answer: "16 tokens per block.".to_owned(),
            reused_prefix_tokens: 256,
            reprefilled_history_tokens: 0,
        }),
        SlashCommandOutcome::from(flm_chat::SlashCommandOutcome::Forked {
            forked_conversation_id: flm_chat::ConversationId::new("conv_fork_1"),
            source_conversation_id: flm_chat::ConversationId::new("conv_parent_1"),
            reused_prefix_tokens: 512,
            initial_prompt: Some("try alternative".to_owned()),
        }),
        SlashCommandOutcome::from(flm_chat::SlashCommandOutcome::Branched {
            branch_id: "branch_1".to_owned(),
            branch_name: "experiment-a".to_owned(),
            reused_prefix_tokens: 64,
        }),
        SlashCommandOutcome::from(flm_chat::SlashCommandOutcome::PlanModeChanged {
            enabled: true,
            approved: false,
        }),
        SlashCommandOutcome::from(flm_chat::SlashCommandOutcome::ThinkingChanged {
            mode: flm_chat::ThinkingMode::Compact,
        }),
        SlashCommandOutcome::from(flm_chat::SlashCommandOutcome::ModelSwitched {
            model_id: "gemma-4-e4b".to_owned(),
        }),
        SlashCommandOutcome::from(flm_chat::SlashCommandOutcome::Clear),
        SlashCommandOutcome::from(flm_chat::SlashCommandOutcome::Undone { message_count: 2 }),
        SlashCommandOutcome::Rewound {
            turns: 2,
            mode: "both".to_owned(),
            target_node_id: "msg_root".to_owned(),
            restored_files_count: 3,
            summary: "Rewound 2 turn(s) (both).".to_owned(),
        },
        SlashCommandOutcome::from(flm_chat::SlashCommandOutcome::Message(
            "Generic status output.".to_owned(),
        )),
    ];

    assert_eq!(variants.len(), 11);

    for outcome in variants {
        let json = serde_json::to_string(&outcome)?;
        assert!(json.contains("\"kind\""));
        let decoded: SlashCommandOutcome = serde_json::from_str(&json)?;
        assert_eq!(decoded, outcome);
    }

    Ok(())
}

#[tokio::test]
async fn execute_slash_command_ffi_projects_structured_outcomes_end_to_end()
-> Result<(), Box<dyn Error>> {
    let guard = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    init_app(create_test_config(&temp_dir)).await?;
    let conv_id = create_conversation("assistant".to_owned()).await?;

    let think = execute_slash_command(conv_id.clone(), "/think compact".to_owned()).await?;
    assert_eq!(
        think,
        SlashCommandOutcome::ThinkingChanged {
            mode: "compact".to_owned(),
        }
    );

    let plan = execute_slash_command(conv_id.clone(), "/plan on".to_owned()).await?;
    assert_eq!(
        plan,
        SlashCommandOutcome::PlanModeChanged {
            enabled: true,
            approved: false,
        }
    );

    let model = execute_slash_command(conv_id.clone(), "/model gemma-4-e4b".to_owned()).await?;
    assert_eq!(
        model,
        SlashCommandOutcome::ModelSwitched {
            model_id: "gemma-4-e4b".to_owned(),
        }
    );
    assert!(
        execute_slash_command(conv_id.clone(), "/model missing-model-xyz".to_owned())
            .await
            .is_err(),
        "/model must reject missing/uninstalled model IDs"
    );

    let branched = execute_slash_command(conv_id.clone(), "/branch alt-ui".to_owned()).await?;
    match branched {
        SlashCommandOutcome::Branched { branch_name, .. } => {
            assert_eq!(branch_name, "alt-ui");
        }
        other => panic!("expected Branched outcome, got {other:?}"),
    }

    let side = execute_slash_command(conv_id.clone(), "/side inspect state".to_owned()).await?;
    match side {
        SlashCommandOutcome::SideOpened {
            parent_conversation_id,
            initial_prompt,
            ..
        } => {
            assert_eq!(parent_conversation_id, conv_id);
            assert_eq!(initial_prompt.as_deref(), Some("inspect state"));
        }
        other => panic!("expected SideOpened outcome, got {other:?}"),
    }

    let forked = execute_slash_command(conv_id.clone(), "/fork deep dive".to_owned()).await?;
    match forked {
        SlashCommandOutcome::Forked {
            source_conversation_id,
            initial_prompt,
            ..
        } => {
            assert_eq!(source_conversation_id, conv_id);
            assert_eq!(initial_prompt.as_deref(), Some("deep dive"));
        }
        other => panic!("expected Forked outcome, got {other:?}"),
    }

    let undone = execute_slash_command(conv_id.clone(), "/undo".to_owned()).await?;
    assert_eq!(undone, SlashCommandOutcome::Undone { message_count: 1 });

    let rewound = execute_slash_command(conv_id.clone(), "/rewind 1 summarize".to_owned()).await?;
    match rewound {
        SlashCommandOutcome::Rewound { turns, mode, .. } => {
            assert_eq!(turns, 1);
            assert_eq!(mode, "summarize");
        }
        other => panic!("expected Rewound outcome, got {other:?}"),
    }

    let cleared = execute_slash_command(conv_id.clone(), "/clear".to_owned()).await?;
    assert_eq!(cleared, SlashCommandOutcome::Clear);

    let json_str = execute_slash_command_json(conv_id, "/skills".to_owned()).await?;
    let decoded: SlashCommandOutcome = serde_json::from_str(&json_str)?;
    assert!(matches!(decoded, SlashCommandOutcome::Message { .. }));

    reset_app();
    drop(guard);
    Ok(())
}
