// verification-level: V5
//! Integration tests for `L114.B.3`:
//! - Every streamed `(chunk_text, token_id)` from `AppServeBackendAdapter` round-trips through
//!   `tokenizer.decode(&[token_id], false)` to the exact chunk text it accompanied (never an ASCII byte).
//! - A request omitting `max_tokens` produces more than `128` tokens when the fixture completion demands it.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend as AgentInferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_ffi::api::embedded_server::{AppServeBackendAdapter, BpeTokenizer, MountedModelMetadata};
use flm_serve::{
    InferenceBackend as ServeInferenceBackend,
    backend::{ChatTemplateStyle, ModelDescriptor, Tokenizer},
};

const UNBOUNDED_FIXTURE_TOKEN_COUNT: usize = 140;

#[derive(Debug)]
struct FixtureStreamHandle {
    events: Mutex<VecDeque<TokenEvent>>,
    last_id: std::sync::atomic::AtomicU32,
}

impl GenerationHandle for FixtureStreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            let next = match self.events.lock() {
                Ok(mut g) => g.pop_front(),
                Err(poisoned) => poisoned.into_inner().pop_front(),
            };
            if let Some(ref ev) = next
                && let Some(id) = ev.token_id()
            {
                self.last_id.store(id, std::sync::atomic::Ordering::Release);
            }
            next
        })
    }

    fn abort(&mut self) {}

    fn last_token_id(&self) -> Option<u32> {
        let id = self.last_id.load(std::sync::atomic::Ordering::Acquire);
        (id != 0).then_some(id)
    }
}

#[derive(Debug)]
struct FixtureAgentBackend {
    caps: BackendCaps,
    tokenizer: Arc<BpeTokenizer>,
}

impl AgentInferenceBackend for FixtureAgentBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let tokenizer = Arc::clone(&self.tokenizer);
        let max_allowed = req
            .max_tokens
            .map_or(UNBOUNDED_FIXTURE_TOKEN_COUNT, |tc| tc.get() as usize);
        let emit_count = UNBOUNDED_FIXTURE_TOKEN_COUNT.min(max_allowed);

        Box::pin(async move {
            let mut queue = VecDeque::with_capacity(emit_count + 1);
            for idx in 0..emit_count {
                // Token IDs 300..440 in BpeTokenizer::mock() are `<mock_N>` vocabulary entries
                // (>= 300, strictly above u8::MAX = 255) whose first byte is '<' (ASCII 60).
                let vocab_id = 300u32 + u32::try_from(idx).expect("idx fits u32");
                let decoded = tokenizer
                    .decode(&[vocab_id], false)
                    .expect("mock tokenizer must decode vocab_id");
                queue.push_back(TokenEvent::content_with_token_id(decoded, Some(vocab_id)));
            }
            queue.push_back(TokenEvent::Finish);
            let handle: Box<dyn GenerationHandle> = Box::new(FixtureStreamHandle {
                events: Mutex::new(queue),
                last_id: std::sync::atomic::AtomicU32::new(0),
            });
            Ok(handle)
        })
    }
}

#[test]
fn streamed_token_ids_round_trip_through_tokenizer_and_omitted_max_tokens_exceeds_128() {
    let tokenizer = Arc::new(BpeTokenizer::mock());
    let dyn_tok: Arc<dyn Tokenizer> = tokenizer.clone();
    let backend = Arc::new(FixtureAgentBackend {
        caps: BackendCaps {
            supports_reasoning: true,
            supports_tools: true,
            max_context_length: TokenCount::new(4096),
            execution_path: ExecutionPath::CpuReference,
        },
        tokenizer: Arc::clone(&tokenizer),
    });

    let adapter = AppServeBackendAdapter::new(
        backend,
        "fixture-qwen3".to_owned(),
        MountedModelMetadata {
            chat_template_style: Some(ChatTemplateStyle::ChatMl),
            model_descriptor: ModelDescriptor::unknown(),
            tokenizer: Some(dyn_tok),
        },
    );

    let mut streamed_pairs: Vec<(String, u32)> = Vec::new();
    let full = adapter
        .generate_stream(
            "Produce more than 128 tokens without truncation.",
            None,
            None,
            Some(42),
            true,
            &mut |chunk, token_id| {
                streamed_pairs.push((chunk.to_owned(), token_id));
                Ok(true)
            },
        )
        .expect("generate_stream must succeed");

    assert_ne!(full, "");
    assert!(
        streamed_pairs.len() > 128,
        "Expected request omitting max_tokens to produce > 128 tokens, got {}",
        streamed_pairs.len()
    );
    assert_eq!(streamed_pairs.len(), UNBOUNDED_FIXTURE_TOKEN_COUNT);

    for (chunk_text, token_id) in &streamed_pairs {
        let first_ascii_byte = chunk_text.bytes().next().map_or(0, u32::from);
        assert_ne!(
            *token_id, first_ascii_byte,
            "Streamed token_id {token_id} must be a vocabulary ID, not the first UTF-8 byte {first_ascii_byte} of '{chunk_text}'"
        );
        let round_tripped = tokenizer
            .decode(&[*token_id], false)
            .expect("tokenizer.decode(&[token_id]) must succeed");
        assert_eq!(
            &round_tripped, chunk_text,
            "Streamed token_id {token_id} decoded to '{round_tripped}', expected '{chunk_text}'"
        );
    }
}
