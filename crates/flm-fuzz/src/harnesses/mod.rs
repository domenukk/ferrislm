#![forbid(unsafe_code)]
//! `L182.A` high-value containment and wire/grammar parser fuzz harnesses:
//!
//! - [`flm_box_containment_fuzz`]: `flm-box` shell evaluation (`BoxSession` / `OsBoxVfs` +
//!   `InMemoryBoxVfs`) and VFS path containment under `Nautilus` shell/path grammars + `Autarkie`
//!   structured VFS operations.
//! - [`safetensors_gguf_header_fuzz`]: `flm-safetensors` (`Header`, `SafeTensors`,
//!   `GgufMappedStore`) malformed header rejection and `< 64 MiB` RSS allocation bound under
//!   `Autarkie` typed header mutations + `LibAFL` `HavocScheduledMutator`.
//! - [`mcp_sse_wire_fuzz`]: MCP JSON-RPC 2.0 wire classification / tool discovery (`flm-agent::mcp`)
//!   and chunked SSE framing (`flm-chat::SseLineParser` + `flm-serve::sse`) under `Nautilus` + `Havoc`.
//! - [`tool_call_stream_grammar_fuzz`]: `flm-agent::parsing` (`StreamingToolParser` 1..17-byte
//!   chunks + `parse_tool_calls_outcome` batch parser) across all 6 tool-call grammar dialects
//!   under `LibAFL Nautilus` + `Autarkie`.

pub mod flm_box_containment_fuzz;
pub mod mcp_sse_wire_fuzz;
pub mod safetensors_gguf_header_fuzz;
pub mod tool_call_stream_grammar_fuzz;
pub mod wesl_tmpl_grammar_fuzz;

pub use flm_box_containment_fuzz::{
    BoxContainmentFuzzReport, BoxStructuredVfsOp, build_box_shell_nautilus_context,
    run_flm_box_containment_fuzz,
};
pub use mcp_sse_wire_fuzz::{
    McpSseWireFuzzReport, build_mcp_jsonrpc_nautilus_context, build_sse_stream_nautilus_context,
    run_mcp_sse_wire_fuzz,
};
pub use safetensors_gguf_header_fuzz::{
    AutarkieGgufHeaderSpec, AutarkieSafeTensorsHeaderSpec, SafetensorsGgufFuzzReport,
    run_safetensors_gguf_header_fuzz,
};
pub use tool_call_stream_grammar_fuzz::{
    AutarkieToolStreamSchedule, FuzzToolDialect, ToolCallStreamGrammarFuzzReport,
    build_tool_call_nautilus_context, run_tool_call_stream_grammar_fuzz,
};
pub use wesl_tmpl_grammar_fuzz::{
    AutarkieWeslTemplateSpec, FuzzWeslOrigin, FuzzWeslStage, WeslTmplGrammarFuzzReport,
    build_wesl_tmpl_nautilus_context, run_wesl_tmpl_grammar_fuzz,
};
