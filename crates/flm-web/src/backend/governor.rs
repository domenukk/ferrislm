//! Decode-level reasoning governor construction for `WebLocalBackend` and `StrataWebRuntime`.

use flm_agent::GenerateRequest;
use flm_engine::{
    Engine, ModelParamShape, ReasoningGovernor, resolve_reasoning_budget,
    think_pair_opened_by_prompt_tail,
};
use flm_model::strata::StrataGeometry;

/// Approximate parameter-count shape of `engine`'s model for reasoning budget sizing.
#[must_use]
pub(super) fn model_param_shape(engine: &Engine) -> ModelParamShape {
    let cfg = &engine.model.config;
    ModelParamShape {
        vocab_size: cfg.vocab_size,
        hidden_size: cfg.hidden_size,
        num_layers: cfg.num_hidden_layers,
        intermediate_size: cfg.intermediate_size,
        num_attention_heads: cfg.num_attention_heads,
        num_kv_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        num_experts: cfg.num_experts,
        moe_intermediate_size: cfg.moe_intermediate_size,
        num_shared_experts: cfg.num_shared_experts,
        shared_expert_intermediate_size: cfg.moe_shared_expert_intermediate_size,
        first_k_dense: cfg.first_k_dense_replace,
    }
}

/// Approximate parameter-count shape of a `StrataGeometry` checkpoint for reasoning budget sizing.
#[must_use]
pub(super) const fn strata_param_shape(geom: &StrataGeometry) -> ModelParamShape {
    let dense_intermediate = if geom.n_expert == 0 { geom.n_ff } else { 0 };
    let num_shared_experts = if geom.n_ff_shared > 0 { 1 } else { 0 };
    ModelParamShape {
        vocab_size: geom.n_vocab,
        hidden_size: geom.n_embd,
        num_layers: geom.n_layers,
        intermediate_size: dense_intermediate,
        num_attention_heads: geom.n_head,
        num_kv_heads: geom.n_head_kv,
        head_dim: geom.head_dim,
        num_experts: geom.n_expert,
        moe_intermediate_size: geom.n_ff,
        num_shared_experts,
        shared_expert_intermediate_size: geom.n_ff_shared,
        first_k_dense: 0,
    }
}

#[must_use]
fn build_governor_for_params(
    req: &GenerateRequest,
    estimated_params: u64,
    opened_pair: Option<usize>,
    token_budget: usize,
) -> Option<ReasoningGovernor> {
    if req.enable_thinking == Some(false) {
        return None;
    }
    let budget = resolve_reasoning_budget(req.reasoning_budget, estimated_params, token_budget);
    tracing::debug!(
        budget,
        estimated_params,
        prompt_opened_think = opened_pair.is_some(),
        "Configured web reasoning governor"
    );
    Some(opened_pair.map_or_else(
        || ReasoningGovernor::awaiting_open(budget),
        |pair| ReasoningGovernor::inside_think(pair, budget),
    ))
}

/// Build the per-request [`ReasoningGovernor`] for standard [`Engine`] web generation.
///
/// Returns `None` only when `req.enable_thinking == Some(false)`. For both `Some(true)` and
/// `None` (Auto), constructs a governor starting inside the active think pair if the prompt tail
/// prefilled an opening delimiter, or awaiting an opening delimiter otherwise.
#[must_use]
pub(super) fn build_web_reasoning_governor(
    engine: &Engine,
    req: &GenerateRequest,
    opened_pair: Option<usize>,
    token_budget: usize,
) -> Option<ReasoningGovernor> {
    let params = model_param_shape(engine).estimate_total_params();
    build_governor_for_params(req, params, opened_pair, token_budget)
}

/// Build the per-request [`ReasoningGovernor`] for `StrataEngine` web generation.
#[must_use]
pub(super) fn build_strata_reasoning_governor(
    req: &GenerateRequest,
    estimated_params: u64,
    prompt_text: &str,
    token_budget: usize,
) -> Option<ReasoningGovernor> {
    let opened_pair = think_pair_opened_by_prompt_tail(prompt_text);
    build_governor_for_params(req, estimated_params, opened_pair, token_budget)
}
