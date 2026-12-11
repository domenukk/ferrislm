// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L114.A.4`: `resolve_max_context_length` and `resolve_context_capacity`
//! are fallible and never saturate an out-of-range `max_position_embeddings` to `u32::MAX`.
#![cfg(test)]

use flm_common::{ContextCapacity, ContextCapacityError, TokenCount};
use flm_engine::ModelConfig;
use flm_runtime::{resolve_context_capacity, resolve_max_context_length};

#[test]
fn test_overflowing_max_position_embeddings_yields_unavailable_and_never_u32_max() {
    let overflow_json = r#"{"model_type":"qwen2","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"vocab_size":256,"max_position_embeddings":4294967296,"rope_theta":1000000.0}"#;
    let overflow_cfg = match ModelConfig::from_json_str(overflow_json) {
        Ok(cfg) => cfg,
        Err(err) => panic!("unexpected config parse error: {err}"),
    };
    assert_eq!(
        overflow_cfg.max_position_embeddings,
        (u32::MAX as usize).saturating_add(1)
    );

    let res = resolve_max_context_length(overflow_cfg.max_position_embeddings);
    assert_eq!(
        res,
        Err(ContextCapacityError::WindowOverflowsU32 {
            raw_value: u64::from(u32::MAX) + 1,
        }),
        "overflowing max_position_embeddings must return Err(WindowOverflowsU32), never u32::MAX"
    );

    let cap = resolve_context_capacity(overflow_cfg.max_position_embeddings);
    assert_eq!(
        cap,
        ContextCapacity::Unavailable {
            reason: ContextCapacityError::WindowOverflowsU32 {
                raw_value: u64::from(u32::MAX) + 1,
            },
        },
        "overflowing max_position_embeddings must resolve to ContextCapacity::Unavailable"
    );
    assert!(cap.is_unavailable());
    assert_eq!(cap.known_tokens(), None);

    // Zero window must also return Err(ZeroContextWindow) / Unavailable.
    let zero_res = resolve_max_context_length(0);
    assert_eq!(zero_res, Err(ContextCapacityError::ZeroContextWindow));

    // Valid window within u32 bounds must return Ok(TokenCount) / Known(TokenCount).
    let valid_res = resolve_max_context_length(32_768);
    assert_eq!(valid_res, Ok(flm_agent::TokenCount::new(32_768)));
    assert_eq!(
        resolve_context_capacity(32_768),
        ContextCapacity::Known(TokenCount::new(32_768))
    );
}
