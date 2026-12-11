//! Reasoning budget mapping and execution across serving surfaces (`L140.C.3`).
//!
//! Maps `reasoning_budget_tokens` and `thinking_budget_tokens` (llama.cpp), `reasoning_effort` (`OpenAI`),
//! `thinking.budget_tokens` (Anthropic), and `think` (Ollama) into an engine [`ReasoningBudget`]
//! and attaches it to the [`ThinkingDfa`] for every generation turn with a thinking channel.

#![forbid(unsafe_code)]

#[cfg(not(target_arch = "wasm32"))]
use std::cell::RefCell;

#[cfg(not(target_arch = "wasm32"))]
use flm_common::TokenId;
#[cfg(not(target_arch = "wasm32"))]
pub use flm_engine::constrained::{ReasoningBudget, ReasoningBudgetState, ThinkingDfa};

#[cfg(not(target_arch = "wasm32"))]
use crate::{backend::InferenceBackend, error::ApiError};

/// Named-constant reasoning budget for `reasoning_effort == "minimal"` (`256` tokens).
pub const REASONING_BUDGET_MINIMAL: usize = 256;
/// Named-constant reasoning budget for `reasoning_effort == "low"` (`1024` tokens).
pub const REASONING_BUDGET_LOW: usize = 1024;
/// Named-constant reasoning budget for `reasoning_effort == "medium"` (`4096` tokens).
pub const REASONING_BUDGET_MEDIUM: usize = 4096;
/// Named-constant reasoning budget for `reasoning_effort == "high"` (`16384` tokens).
pub const REASONING_BUDGET_HIGH: usize = 16384;
/// Named-constant reasoning budget for `reasoning_effort == "max"` (`32768` tokens).
pub const REASONING_BUDGET_MAX: usize = 32768;

/// Default token ID used for closing `</think>` sequence when detokenization fallback is required.
#[cfg(not(target_arch = "wasm32"))]
const FALLBACK_THINK_CLOSE_TOKEN_ID: u32 = 3;

/// Parse an effort string (or numeric string) into a concrete token budget count (`L140.C.3`).
#[must_use]
pub fn parse_reasoning_effort_to_budget(effort: &str) -> Option<usize> {
    let trimmed = effort.trim();
    match trimmed.parse::<usize>() {
        Ok(parsed) => Some(parsed),
        Err(_err) => match trimmed.to_ascii_lowercase().as_str() {
            "minimal" => Some(REASONING_BUDGET_MINIMAL),
            "low" => Some(REASONING_BUDGET_LOW),
            "medium" => Some(REASONING_BUDGET_MEDIUM),
            "high" => Some(REASONING_BUDGET_HIGH),
            "max" => Some(REASONING_BUDGET_MAX),
            _ => None,
        },
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native_reasoning_budget {
    use super::{
        ApiError, FALLBACK_THINK_CLOSE_TOKEN_ID, InferenceBackend, ReasoningBudget, RefCell,
        ThinkingDfa, TokenId,
    };

    /// Return `true` if `backend` has a native or chat-template-declared thinking channel (`L140.C.3`).
    #[must_use]
    pub fn model_has_thinking_channel(backend: &dyn InferenceBackend) -> bool {
        if backend.supports_reasoning() {
            return true;
        }
        match backend.template_caps() {
            Ok(caps) => caps.supports_reasoning(),
            Err(err) => {
                tracing::debug!(error = %err, model = backend.model_name(), "failed reading template caps");
                false
            }
        }
    }

    /// Validate that `backend` possesses a thinking channel if `budget_tokens` was requested (`L140.C.3`).
    ///
    /// # Errors
    /// Returns [`ApiError::bad_request`] naming the missing thinking channel if a budget is requested
    /// for a model without reasoning capabilities.
    pub fn validate_thinking_channel_if_budget_requested(
        budget_tokens: Option<usize>,
        backend: &dyn InferenceBackend,
    ) -> Result<(), ApiError> {
        if budget_tokens.is_some() && !model_has_thinking_channel(backend) {
            return Err(ApiError::bad_request(format!(
                "Model '{}' does not have a thinking channel to apply reasoning budget",
                backend.model_name()
            )));
        }
        Ok(())
    }

    /// Construct a [`ReasoningBudget`] for `backend` configured with `budget_tokens` limit (`L140.C.3`).
    #[must_use]
    pub fn build_reasoning_budget(
        budget_tokens: Option<usize>,
        backend: &dyn InferenceBackend,
    ) -> Option<ReasoningBudget> {
        let limit = budget_tokens?;
        let close_delim = match backend.chat_template_style() {
            Ok(style) => style.thinking_close_delimiter(),
            Err(err) => {
                tracing::trace!(error = %err, "chat_template_style unavailable for reasoning_budget close delimiter");
                "</think>"
            }
        };
        let close_sequence = match backend.encode(close_delim, false) {
            Ok(ids) if !ids.is_empty() => ids.into_iter().map(TokenId::new).collect(),
            Ok(_empty) => vec![TokenId::new(FALLBACK_THINK_CLOSE_TOKEN_ID)],
            Err(err) => {
                tracing::debug!(error = %err, "encode </think> fallback to default token");
                vec![TokenId::new(FALLBACK_THINK_CLOSE_TOKEN_ID)]
            }
        };
        let budget_i32 = match i32::try_from(limit).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => i32::MAX,
        };
        Some(ReasoningBudget::new(Some(budget_i32), close_sequence))
    }

    /// Construct a [`ThinkingDfa`] for generation, attaching the reasoning budget if configured (`L140.C.3`).
    #[must_use]
    pub fn build_thinking_dfa_for_generation(
        budget_tokens: Option<usize>,
        backend: &dyn InferenceBackend,
    ) -> ThinkingDfa {
        let mut dfa = ThinkingDfa::new(flm_engine::CompiledSchema::any());
        if let Some(budget) = build_reasoning_budget(budget_tokens, backend) {
            dfa = dfa.with_reasoning_budget(budget);
        }
        dfa
    }

    thread_local! {
        #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
        static ACTIVE_THINKING_DFA: RefCell<Option<ThinkingDfa>> = const { RefCell::new(None) };
        #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
        static ACTIVE_REASONING_BUDGET: RefCell<Option<ReasoningBudget>> = const { RefCell::new(None) };
    }

    /// RAII guard restoring previous active [`ThinkingDfa`] and [`ReasoningBudget`] on scope exit (`L140.C.3`).
    #[derive(Debug)]
    pub struct ActiveThinkingDfaGuard {
        prev_dfa: Option<ThinkingDfa>,
        prev_budget: Option<ReasoningBudget>,
    }

    impl Drop for ActiveThinkingDfaGuard {
        fn drop(&mut self) {
            let prev_d = self.prev_dfa.take();
            let prev_b = self.prev_budget.take();
            ACTIVE_THINKING_DFA.with(|cell| {
                *cell.borrow_mut() = prev_d;
            });
            ACTIVE_REASONING_BUDGET.with(|cell| {
                *cell.borrow_mut() = prev_b;
            });
        }
    }

    /// Execute `f` with `dfa` installed as the active thread-local [`ThinkingDfa`] (`L140.C.3`).
    pub fn with_active_thinking_dfa<R>(dfa: Option<ThinkingDfa>, f: impl FnOnce() -> R) -> R {
        let budget = dfa.as_ref().and_then(|d| d.reasoning_budget().cloned());
        let prev_dfa =
            ACTIVE_THINKING_DFA.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), dfa));
        let prev_budget =
            ACTIVE_REASONING_BUDGET.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), budget));
        let _guard = ActiveThinkingDfaGuard {
            prev_dfa,
            prev_budget,
        };
        f()
    }

    /// Return a clone of the currently active thread-local [`ThinkingDfa`], if any (`L140.C.3`).
    #[must_use]
    pub fn active_thinking_dfa() -> Option<ThinkingDfa> {
        ACTIVE_THINKING_DFA.with(|cell| cell.borrow().clone())
    }

    /// Take the currently active thread-local [`ThinkingDfa`] out of the cell (`L140.C.3`).
    #[must_use]
    pub fn take_active_thinking_dfa() -> Option<ThinkingDfa> {
        ACTIVE_THINKING_DFA.with(|cell| cell.borrow_mut().take())
    }

    /// Return a clone of the currently active thread-local [`ReasoningBudget`], if any (`L140.C.3`).
    #[must_use]
    pub fn active_reasoning_budget() -> Option<ReasoningBudget> {
        ACTIVE_REASONING_BUDGET.with(|cell| cell.borrow().clone())
    }

    /// Take the currently active thread-local [`ReasoningBudget`] out of the cell (`L140.C.3`).
    #[must_use]
    pub fn take_active_reasoning_budget() -> Option<ReasoningBudget> {
        ACTIVE_REASONING_BUDGET.with(|cell| cell.borrow_mut().take())
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native_reasoning_budget::*;
