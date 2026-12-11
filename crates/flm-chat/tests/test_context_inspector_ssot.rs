// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `L114.A.5` & `L114.A.6`: Unified `ContextInspectorReport` + `BackendTokenCounter` SSOT.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    BackendCaps, BackendTokenCounter, ContextBudgetConfig, ExecutionPath, GenerateFuture,
    GenerateRequest, InferenceBackend, TokenCount, TokenCounter,
};

#[derive(Debug)]
struct CustomCountBackend {
    caps: BackendCaps,
}

impl Default for CustomCountBackend {
    fn default() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(16_384),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for CustomCountBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn count_tokens(&self, text: &str) -> Option<TokenCount> {
        let word_count = match u32::try_from(text.split_whitespace().count()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        Some(TokenCount::new(word_count.saturating_mul(3)))
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(std::future::ready(Err("mock".to_owned())))
    }
}

#[test]
fn test_context_inspector_ssot_uses_backend_token_counter_and_caps() {
    let backend: Arc<dyn InferenceBackend> = Arc::new(CustomCountBackend::default());
    let counter = BackendTokenCounter::new(Arc::clone(&backend));
    assert_eq!(counter.count_tokens("hello world from rust"), 12);

    let budget_cfg = ContextBudgetConfig::from_backend_caps(backend.caps(), Some(2048), 256);
    assert_eq!(budget_cfg.max_context_tokens, 16_384);
    assert_eq!(budget_cfg.reserved_completion_tokens, 2048);
    assert_eq!(budget_cfg.safety_margin, 256);
}
