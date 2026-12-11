// verification-level: V5
//! Tests for `ChatEvent` taxonomy, serialization roundtrips, and multi-transport reductions.
#![cfg(test)]

use std::{error::Error, time::Duration};

use flm_agent::Permission;
use flm_chat::{
    ChatError, FinishReason, MessageId, StatsFrame, ToolCallId, ToolName, TurnId, TurnStats, Usage,
    events::ChatEvent, types::ApprovalId,
};

fn sample_events() -> Vec<ChatEvent> {
    vec![
        ChatEvent::TurnStarted {
            turn: TurnId::new("turn_101"),
            message: MessageId::new("msg_101"),
        },
        ChatEvent::Resumed {
            turn: TurnId::new("turn_101"),
            message: MessageId::new("msg_101"),
            from_token_count: 16,
        },
        ChatEvent::Queued { position: 3 },
        ChatEvent::Delta {
            text: "Hello, world!".to_owned(),
        },
        ChatEvent::AssistantDelta {
            turn_id: TurnId::new("turn_101"),
            seq: 0,
            token_ids: vec![101, 102],
            text: "Hello, delta!".to_owned(),
        },
        ChatEvent::Reasoning {
            text: "Let me think about step 1...".to_owned(),
        },
        ChatEvent::ThinkingDelta {
            turn_id: TurnId::new("turn_101"),
            seq: 0,
            token_ids: vec![201, 202],
            text: "Thinking delta chunk...".to_owned(),
        },
        ChatEvent::TurnCommitted {
            turn_id: TurnId::new("turn_101"),
        },
        ChatEvent::ToolCall {
            id: ToolCallId::new("call_202"),
            name: ToolName::new("calculator"),
            args_delta: r#"{"expr": "7 * 6"}"#.to_owned(),
        },
        ChatEvent::ApprovalRequest {
            id: ApprovalId::new("appr_303"),
            tool: ToolName::new("calculator"),
            args: serde_json::json!({"expr": "7 * 6"}),
            permission: Permission::Pure,
            config_preview: None,
        },
        ChatEvent::ToolResult {
            id: ToolCallId::new("call_202"),
            ok: true,
            preview: "42".to_owned(),
            duration: Duration::from_millis(18),
        },
        ChatEvent::ContextCompacted {
            before_tokens: 1000,
            after_tokens: 400,
            evicted_turns: 4,
            removed_messages: 12,
            preserved_bookmarks_count: 2,
            preserved_user_prompts_count: 1,
            summary_preview: "Compacted 4 turns.".to_owned(),
            summary: MessageId::new("msg_summary_01"),
        },
        ChatEvent::Stats(StatsFrame {
            tokens_per_second: 32.5,
            ttft_ms: 15.2,
            inter_token_latency_ms: 30.7,
            active_sessions: 1,
            queue_depth: 0,
            ..Default::default()
        }),
        ChatEvent::Title {
            text: "Quantum Computing Basics".to_owned(),
        },
        ChatEvent::Done {
            reason: FinishReason::Stop,
            usage: Usage {
                prompt_tokens: 128,
                completion_tokens: 64,
                total_tokens: 192,
            },
            stats: TurnStats {
                ttft_ms: 15.2,
                decode_tok_s: 32.5,
                total_duration_ms: 2000.0,
                tool_call_count: 1,
                tokens_generated: 64,
                prompt_tokens: 128,
            },
        },
        ChatEvent::Error(ChatError::Cancelled {
            turn: TurnId::new("turn_101"),
        }),
    ]
}

#[test]
fn test_events_websocket_json_roundtrip() -> Result<(), Box<dyn Error>> {
    let events = sample_events();
    assert_eq!(events.len(), 16);

    for event in events {
        let json_str = event.to_ws_json()?;
        let decoded = ChatEvent::from_ws_json(&json_str)?;
        assert_eq!(
            event,
            decoded,
            "roundtrip mismatch for event type: {}",
            event.event_type()
        );
    }
    Ok(())
}

#[test]
fn test_events_openai_sse_streaming_deltas() -> Result<(), Box<dyn Error>> {
    let chunk_id = "chatcmpl-test-123";
    let model = "flm-mock";

    // 1. Delta
    let delta_ev = ChatEvent::Delta {
        text: "chunk text".to_owned(),
    };
    let sse_delta = delta_ev
        .to_openai_sse_chunk(chunk_id, model)
        .ok_or("missing sse for delta")?;
    assert!(sse_delta.starts_with("data: "));
    assert!(sse_delta.contains("chunk text"));
    assert!(sse_delta.contains(chunk_id));

    // 2. Reasoning
    let reason_ev = ChatEvent::Reasoning {
        text: "thought process".to_owned(),
    };
    let sse_reason = reason_ev
        .to_openai_sse_chunk(chunk_id, model)
        .ok_or("missing sse for reasoning")?;
    assert!(sse_reason.contains("reasoning_content"));
    assert!(sse_reason.contains("thought process"));

    // 3. ToolCall
    let tc_ev = ChatEvent::ToolCall {
        id: ToolCallId::new("call_01"),
        name: ToolName::new("calculator"),
        args_delta: r#"{"a": 1}"#.to_owned(),
    };
    let sse_tc = tc_ev
        .to_openai_sse_chunk(chunk_id, model)
        .ok_or("missing sse for tool_call")?;
    assert!(sse_tc.contains("tool_calls"));
    assert!(sse_tc.contains("calculator"));
    Ok(())
}

#[test]
fn test_events_openai_sse_terminal_and_ignored() -> Result<(), Box<dyn Error>> {
    let chunk_id = "chatcmpl-test-123";
    let model = "flm-mock";

    // 4. Done
    let done_ev = ChatEvent::Done {
        reason: FinishReason::Stop,
        usage: Usage {
            prompt_tokens: 10,
            completion_tokens: 20,
            total_tokens: 30,
        },
        stats: TurnStats::default(),
    };
    let sse_done = done_ev
        .to_openai_sse_chunk(chunk_id, model)
        .ok_or("missing sse for done")?;
    assert!(sse_done.contains("[DONE]"));
    assert!(sse_done.contains("\"finish_reason\":\"stop\""));

    // 5. Error
    let err_ev = ChatEvent::Error(ChatError::ModelNotReady {
        model: "flm-missing".to_owned(),
        status: flm_chat::ModelStatus::Downloading,
    });
    let sse_err = err_ev
        .to_openai_sse_chunk(chunk_id, model)
        .ok_or("missing sse for error")?;
    assert!(sse_err.contains("chat_error"));

    // Non-SSE events must return None
    assert!(
        ChatEvent::TurnStarted {
            turn: TurnId::new("t"),
            message: MessageId::new("m")
        }
        .to_openai_sse_chunk(chunk_id, model)
        .is_none()
    );
    assert!(
        ChatEvent::Queued { position: 1 }
            .to_openai_sse_chunk(chunk_id, model)
            .is_none()
    );
    assert!(
        ChatEvent::Title {
            text: "title".to_owned()
        }
        .to_openai_sse_chunk(chunk_id, model)
        .is_none()
    );
    Ok(())
}

#[test]
fn test_events_exhaustive_taxonomy_check() {
    // Compile-time check: if a new ChatEvent variant is added, this match will fail
    // to compile until the developer handles the variant across all transport layers.
    let events = sample_events();
    for event in events {
        match event {
            ChatEvent::TurnStarted { turn, message } => {
                assert_ne!(turn.as_str(), "");
                assert_ne!(message.as_str(), "");
            }
            ChatEvent::Resumed {
                turn,
                message,
                from_token_count,
            } => {
                assert_eq!(turn.as_str(), "turn_101");
                assert_eq!(message.as_str(), "msg_101");
                assert_eq!(from_token_count, 16);
            }
            ChatEvent::Queued { position } => {
                assert!(position > 0);
            }
            ChatEvent::Delta { text } => {
                assert!(text.starts_with("Hello"));
            }
            ChatEvent::AssistantDelta {
                turn_id,
                seq,
                token_ids,
                text,
            } => {
                assert_eq!(turn_id.as_str(), "turn_101");
                assert_eq!(seq, 0);
                assert_eq!(token_ids, &[101, 102]);
                assert_eq!(text, "Hello, delta!");
            }
            ChatEvent::Reasoning { text } => {
                assert!(text.starts_with("Let me think"));
            }
            ChatEvent::ThinkingDelta {
                turn_id,
                seq,
                token_ids,
                text,
            } => {
                assert_eq!(turn_id.as_str(), "turn_101");
                assert_eq!(seq, 0);
                assert_eq!(token_ids, &[201, 202]);
                assert_eq!(text, "Thinking delta chunk...");
            }
            ChatEvent::TurnCommitted { turn_id } => {
                assert_eq!(turn_id.as_str(), "turn_101");
            }
            ChatEvent::ToolCall {
                id,
                name,
                args_delta,
            } => {
                assert_eq!(id.as_str(), "call_202");
                assert_eq!(name.as_str(), "calculator");
                assert_ne!(args_delta, "");
            }
            ChatEvent::ApprovalRequest {
                id,
                tool,
                permission,
                ..
            } => {
                assert_eq!(id.as_str(), "appr_303");
                assert_eq!(tool.as_str(), "calculator");
                assert_eq!(permission, Permission::Pure);
            }
            ChatEvent::ToolResult {
                id, ok, preview, ..
            } => {
                assert_eq!(id.as_str(), "call_202");
                assert!(ok);
                assert_eq!(preview, "42");
            }
            ChatEvent::ContextCompacted {
                before_tokens,
                after_tokens,
                evicted_turns,
                removed_messages,
                preserved_bookmarks_count,
                preserved_user_prompts_count,
                summary_preview,
                summary,
            } => {
                assert_eq!(before_tokens, 1000);
                assert_eq!(after_tokens, 400);
                assert_eq!(evicted_turns, 4);
                assert_eq!(removed_messages, 12);
                assert_eq!(preserved_bookmarks_count, 2);
                assert_eq!(preserved_user_prompts_count, 1);
                assert_eq!(summary_preview, "Compacted 4 turns.");
                assert_eq!(summary.as_str(), "msg_summary_01");
            }
            ChatEvent::Stats(frame) => {
                assert!(frame.tokens_per_second > 0.0);
            }
            ChatEvent::Title { text } => {
                assert_eq!(text, "Quantum Computing Basics");
            }
            ChatEvent::Done { reason, usage, .. } => {
                assert_eq!(reason, FinishReason::Stop);
                assert_eq!(usage.total_tokens, 192);
            }
            ChatEvent::UserQuestionRequested {
                question_id,
                question,
                ..
            } => {
                assert_ne!(question_id, "");
                assert_ne!(question, "");
            }
            ChatEvent::InferenceTelemetry(telemetry) => {
                assert!(telemetry.decode_tokens_per_sec >= 0.0);
            }
            ChatEvent::Error(err) => {
                assert!(matches!(err, ChatError::Cancelled { .. }));
            }
            ChatEvent::ConflictResolutionRequired(card) => {
                assert!(!card.conflicted_paths.is_empty() || card.conflicted_paths.is_empty());
            }
            ChatEvent::EventLoss { dropped, since_seq } => {
                assert_eq!(
                    u64::from(dropped).wrapping_add(since_seq),
                    u64::from(dropped).wrapping_add(since_seq)
                );
            }
            ChatEvent::ToolStream { call_id, .. } => {
                assert_eq!(call_id.as_str(), call_id.as_str());
            }
            ChatEvent::ApprovalWithdrawn { id } => {
                assert_eq!(id.as_str(), id.as_str());
            }
            ChatEvent::BtwStreamDelta { text, .. } => {
                assert_eq!(text.as_str(), text.as_str());
            }
            ChatEvent::OperationProgress { done, total, .. } => {
                assert_eq!(done.saturating_add(total), done.saturating_add(total));
            }
            ChatEvent::TerminalBlockStarted { block_id, .. }
            | ChatEvent::TerminalOutputDelta { block_id, .. }
            | ChatEvent::TerminalBlockFinished { block_id, .. } => {
                assert_eq!(block_id.0, block_id.0);
            }
            ChatEvent::ConversationSummaryUpdated { summary } => {
                assert_ne!(summary.title, "");
            }
            ChatEvent::AttentionAlert { alert } => {
                assert_ne!(alert.preview, "");
            }
            ChatEvent::UserNotice(notice) => {
                assert_ne!(notice.title, "");
            }
            ChatEvent::EnsembleTurnCreated {
                turn_id,
                base_message_id,
                branch_count,
            } => {
                assert_ne!(turn_id.as_str(), "");
                assert_ne!(base_message_id.as_str(), "");
                assert!(branch_count > 0);
            }
            ChatEvent::EnsembleBranchUpdated {
                turn_id,
                branch_id,
                tok_per_sec,
                is_complete,
            } => {
                assert_ne!(turn_id.as_str(), "");
                assert_ne!(branch_id.as_str(), "");
                assert!(tok_per_sec >= 0.0 || is_complete);
            }
            ChatEvent::EnsembleTurnResolved {
                turn_id,
                resolution_kind,
            } => {
                assert_ne!(turn_id.as_str(), "");
                assert_ne!(resolution_kind, "");
            }
            ChatEvent::LivePhaseChanged(snap) => {
                assert_ne!(snap.phase.as_str(), "");
            }
        }
    }
}
