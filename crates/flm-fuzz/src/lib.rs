#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
//!
//! Coverage-guided `LibAFL`, `#[derive(Autarkie)]`, and `LibAFL Nautilus` fuzzing library (`L182.A`).
//!
//! Exposes `HitcountsMapObserver` / `StdMapObserver` + `MaxMapFeedback` differential, containment,
//! and wire/grammar fuzzing harnesses (`L72.F.7`, `L94.D.1`, `L110.O.2`, `L137.H.1`, `L141.B.2`,
//! `L143.B.2`, `L182.A`).

extern crate self as flm_fuzz;

pub mod async_lifecycle_fuzz;
pub mod autarkie;
pub mod coverage;
pub mod harnesses;
pub mod l110_grammar_thinking_rollback;
pub mod l110_kv_shift_and_swa_ring;
pub mod l110_quant_simd_and_flash_attn;
pub mod l137_llama_cpp_parity_fuzz;
pub mod l141_int_dot_fuzz;
pub mod linkifier_fuzz;
pub mod nautilus;
pub mod parser_stream_fuzz;

pub use coverage::{
    COVERAGE_MAP_SIZE, COVERAGE_OBSERVER_NAME, CorpusGrowthReport, CoverageCampaignStats,
    CoverageMapObserver, CoverageRecorder, DEFAULT_COVERAGE_MAP_SIZE, FuzzStdState,
    InprocExecWriteGuard, NonInprocTestReadGuard, SyncedHitcountsMapObserver,
    acquire_inprocess_executor_lock, acquire_non_inproc_test_guard, campaign_covered_entries,
    classify_hitcount, record_branch, record_edge, record_state, record_value_class,
    reset_campaign_coverage, reset_execution_coverage, run_coverage_guided_bytes_campaign,
    run_coverage_guided_campaign, run_coverage_guided_campaign_with_mutator,
    run_coverage_guided_custom_campaign,
};
pub use harnesses::{
    AutarkieGgufHeaderSpec, AutarkieSafeTensorsHeaderSpec, AutarkieToolStreamSchedule,
    BoxContainmentFuzzReport, BoxStructuredVfsOp, FuzzToolDialect, McpSseWireFuzzReport,
    SafetensorsGgufFuzzReport, ToolCallStreamGrammarFuzzReport, WeslTmplGrammarFuzzReport,
    build_box_shell_nautilus_context, build_mcp_jsonrpc_nautilus_context,
    build_sse_stream_nautilus_context, build_tool_call_nautilus_context,
    build_wesl_tmpl_nautilus_context, run_flm_box_containment_fuzz, run_mcp_sse_wire_fuzz,
    run_safetensors_gguf_header_fuzz, run_tool_call_stream_grammar_fuzz,
    run_wesl_tmpl_grammar_fuzz,
};
pub use l137_llama_cpp_parity_fuzz::{
    FimPromptFuzzCase, FimPromptFuzzReport, GgufShardFuzzReport, IswaRingFuzzCase,
    IswaRingFuzzReport, L137AllFuzzReports, ReasoningBudgetFuzzReport, RerankDtoFuzzCase,
    RerankDtoFuzzReport, SamplerChainFuzzCase, SamplerChainFuzzReport, SlotsActionFuzzReport,
    fim_prompt_fuzz, gguf_shard_fuzz, iswa_ring_fuzz, reasoning_budget_fuzz, rerank_dto_fuzz,
    run_all_l137_fuzz_harnesses, sampler_chain_fuzz, slots_action_fuzz,
    validate_gguf_shard_descriptor, validate_slot_filename_in_dir,
};
pub use l141_int_dot_fuzz::{
    IntDotFuzzCase, IntDotFuzzReport, int_dot_fuzz, int_dot_fuzz_with_growth,
};
pub use parser_stream_fuzz::{
    DEFAULT_PARSER_STREAM_SEED, ParserStreamFuzzReport, parser_stream_fuzz,
    parser_stream_fuzz_with_growth, parser_stream_fuzz_with_seed,
};

const OK_VERDICT_FIELD: &str = "ok";

/// Returns the compiled boolean `ok` verdict schema for thinking-DFA fuzzers.
///
/// Matches `{"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}`
/// across `L110.O.2` and `L137.H.1`.
#[must_use]
pub fn ok_verdict_compiled_schema() -> flm_engine::CompiledSchema {
    flm_engine::CompiledSchema {
        root: flm_engine::SchemaNode::Object(flm_engine::ObjectSchema {
            properties: vec![(OK_VERDICT_FIELD.to_owned(), flm_engine::SchemaNode::Boolean)],
            required: vec![OK_VERDICT_FIELD.to_owned()],
            additional_properties: true,
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use flm_engine::constrained::ThinkingDfa;

    use super::ok_verdict_compiled_schema;

    #[test]
    fn test_ok_verdict_compiled_schema_matches_parsed_schema() {
        let schema = ok_verdict_compiled_schema();
        let parsed_res = flm_engine::CompiledSchema::from_str(
            r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#,
        );
        assert!(parsed_res.is_ok());
        let Ok(parsed) = parsed_res else {
            return;
        };
        assert_eq!(schema, parsed);

        let mut dfa = ThinkingDfa::new(schema);
        assert!(
            dfa.feed_str("<think>reasoning</think>{\"ok\":true}")
                .is_ok()
        );
        assert!(dfa.is_accepting());
    }
}
