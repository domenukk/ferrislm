// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for FFI stream coalescing, UTF-8 detokenization, and backpressure.
#![cfg(test)]

use std::{error::Error, time::Duration};

use flm_chat::{
    ChatEvent, StatsFrame,
    types::{FinishReason, TurnStats, Usage},
};
use flm_ffi::{StreamCoalescer, Utf8Detokenizer};

#[test]
fn test_utf8_detokenizer_multibyte_split() {
    let mut detok = Utf8Detokenizer::new();

    // 4-byte emoji: 🦀 = [0xF0, 0x9F, 0xA6, 0x80]
    let b1 = [0xF0];
    let b2 = [0x9F, 0xA6];
    let b3 = [0x80];

    let p1 = detok.ingest(&b1);
    assert_eq!(p1, "");

    let p2 = detok.ingest(&b2);
    assert_eq!(p2, "");

    let p3 = detok.ingest(&b3);
    assert_eq!(p3, "🦀");

    // 3-byte Japanese: 日 = [0xE6, 0x97, 0xA5]
    let j1 = [0xE6, 0x97];
    let j2 = [0xA5];
    assert_eq!(detok.ingest(&j1), "");
    assert_eq!(detok.ingest(&j2), "日");

    // 2-byte accented: é = [0xC3, 0xA9]
    let e1 = [0xC3];
    let e2 = [0xA9];
    assert_eq!(detok.ingest(&e1), "");
    assert_eq!(detok.ingest(&e2), "é");

    // Incomplete flush at end of stream returns lossy string
    let broken = [0xF0, 0x9F];
    assert_eq!(detok.ingest(&broken), "");
    let flushed = detok.flush_remaining();
    assert_ne!(flushed, "");
    assert_eq!(detok.flush_remaining(), "");
}

#[test]
fn test_sentence_boundary_flushing() -> Result<(), Box<dyn Error>> {
    let mut coalescer = StreamCoalescer::new();

    // Ingest "Hello" -> not flushed immediately (no punctuation, within 16ms)
    let evs1 = coalescer.handle_event(
        ChatEvent::Delta {
            text: "Hello".to_owned(),
        },
        false,
    );
    assert_eq!(evs1.len(), 0);

    // Ingest " world." -> ends with '.' -> triggers immediate flush
    let evs2 = coalescer.handle_event(
        ChatEvent::Delta {
            text: " world.".to_owned(),
        },
        false,
    );
    assert_eq!(evs2.len(), 1);
    match &evs2[0] {
        ChatEvent::Delta { text } => assert_eq!(text, "Hello world."),
        _ => return Err("Expected Delta event".into()),
    }

    // Ingest with newline "\n" -> triggers immediate flush
    let evs3 = coalescer.handle_event(
        ChatEvent::Delta {
            text: "Next line\n".to_owned(),
        },
        false,
    );
    assert_eq!(evs3.len(), 1);
    match &evs3[0] {
        ChatEvent::Delta { text } => assert_eq!(text, "Next line\n"),
        _ => return Err("Expected Delta event".into()),
    }

    // Ingest with question mark "?" -> triggers immediate flush
    let evs4 = coalescer.handle_event(
        ChatEvent::Delta {
            text: "Is this ready?".to_owned(),
        },
        false,
    );
    assert_eq!(evs4.len(), 1);
    match &evs4[0] {
        ChatEvent::Delta { text } => assert_eq!(text, "Is this ready?"),
        _ => return Err("Expected Delta event".into()),
    }

    // Ingest with exclamation mark "!" -> triggers immediate flush
    let evs5 = coalescer.handle_event(
        ChatEvent::Delta {
            text: "Yes!".to_owned(),
        },
        false,
    );
    assert_eq!(evs5.len(), 1);
    match &evs5[0] {
        ChatEvent::Delta { text } => assert_eq!(text, "Yes!"),
        _ => return Err("Expected Delta event".into()),
    }

    Ok(())
}

#[test]
fn test_backpressure_priority() -> Result<(), Box<dyn Error>> {
    let mut coalescer = StreamCoalescer::new();

    // 1. Under backpressure (is_sink_congested = true), Stats frames are dropped
    let stats_event = ChatEvent::Stats(StatsFrame {
        tokens_per_second: 50.0,
        ttft_ms: 10.0,
        inter_token_latency_ms: 20.0,
        active_sessions: 1,
        queue_depth: 0,
        ..Default::default()
    });
    let evs_stats = coalescer.handle_event(stats_event, true);
    assert_eq!(evs_stats.len(), 0);
    assert_eq!(coalescer.metrics().dropped_stats, 1);

    // 2. Under backpressure, Reasoning frames are dropped
    let reasoning_event = ChatEvent::Reasoning {
        text: "Thinking carefully...".to_owned(),
    };
    let evs_reasoning = coalescer.handle_event(reasoning_event, true);
    assert_eq!(evs_reasoning.len(), 0);
    assert_eq!(coalescer.metrics().dropped_reasoning, 1);

    // 3. Deltas are NEVER dropped under backpressure (buffered)
    let delta_event = ChatEvent::Delta {
        text: "Important message token".to_owned(),
    };
    let evs_delta = coalescer.handle_event(delta_event, true);
    assert_eq!(evs_delta.len(), 0);
    // Buffered delta still intact
    let final_ev = coalescer.flush_final();
    assert!(final_ev.is_some());
    match final_ev {
        Some(ChatEvent::Delta { text }) => assert_eq!(text, "Important message token"),
        _ => return Err("Expected Delta".into()),
    }

    // 4. Done event is NEVER dropped under backpressure
    let done_event = ChatEvent::Done {
        reason: FinishReason::Stop,
        usage: Usage {
            prompt_tokens: 10,
            completion_tokens: 20,
            total_tokens: 30,
        },
        stats: TurnStats {
            ttft_ms: 12.0,
            decode_tok_s: 45.0,
            total_duration_ms: 100.0,
            tool_call_count: 0,
            tokens_generated: 20,
            prompt_tokens: 10,
        },
    };
    let evs_done = coalescer.handle_event(done_event, true);
    assert_eq!(evs_done.len(), 1);
    match &evs_done[0] {
        ChatEvent::Done { reason, .. } => assert_eq!(*reason, FinishReason::Stop),
        _ => return Err("Expected Done".into()),
    }

    Ok(())
}

#[tokio::test]
async fn test_10k_token_feed_coalescing_and_integrity() -> Result<(), Box<dyn Error>> {
    let mut coalescer = StreamCoalescer::new();
    let mut reconstructed = String::new();
    let mut total_emitted_deltas = 0;

    let sample_words = ["apple", "banana", "cherry", "date", "elderberry", "fig"];

    // Feed 10,000 token deltas
    for i in 0..10_000 {
        let word_idx = i % sample_words.len();
        let mut token = sample_words
            .get(word_idx)
            .copied()
            .unwrap_or("word")
            .to_owned();

        // Every 50 tokens, add a sentence terminator
        if i % 50 == 49 {
            token.push('.');
        }
        token.push(' ');

        let evs = coalescer.handle_event(ChatEvent::Delta { text: token }, false);
        for ev in evs {
            if let ChatEvent::Delta { text } = ev {
                reconstructed.push_str(&text);
                total_emitted_deltas += 1;
            }
        }

        // Simulate a small delay every 100 tokens to test timer-based flushes
        if i % 200 == 199 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    // Flush any remaining buffered tail
    if let Some(ChatEvent::Delta { text }) = coalescer.flush_final() {
        reconstructed.push_str(&text);
        total_emitted_deltas += 1;
    }

    // Total emitted deltas must be significantly less than 10,000 due to coalescing
    assert!(
        total_emitted_deltas < 1_000,
        "Expected significant coalescing (<1000 flushes for 10k tokens), got {total_emitted_deltas}"
    );

    // Assert that the reconstructed text matches all tokens without any loss
    let expected_words_count = 10_000;
    let actual_words_count = reconstructed.split_whitespace().count();
    assert_eq!(
        actual_words_count, expected_words_count,
        "Reconstructed text word count must exactly match 10,000"
    );

    Ok(())
}

#[test]
fn test_reasoning_coalescing_and_ordering_before_delta() {
    let mut coalescer = StreamCoalescer::new();

    // Non-punctuated thinking tokens coalesce instead of emitting 1 event per token.
    assert_eq!(
        coalescer.handle_event(
            ChatEvent::Reasoning {
                text: "Let".to_owned(),
            },
            false,
        ),
        Vec::<ChatEvent>::new()
    );
    assert_eq!(
        coalescer.handle_event(
            ChatEvent::Reasoning {
                text: " me check".to_owned(),
            },
            false,
        ),
        Vec::<ChatEvent>::new()
    );

    // Transitioning to visible Delta flushes accumulated Reasoning first in exact causal order.
    let on_delta = coalescer.handle_event(
        ChatEvent::Delta {
            text: "Done.".to_owned(),
        },
        false,
    );
    assert_eq!(on_delta.len(), 2);
    assert!(
        matches!(&on_delta[0], ChatEvent::Reasoning { text } if text == "Let me check"),
        "expected coalesced Reasoning first, got {:?}",
        on_delta[0]
    );
    assert!(
        matches!(&on_delta[1], ChatEvent::Delta { text } if text == "Done."),
        "expected Delta second, got {:?}",
        on_delta[1]
    );
}
