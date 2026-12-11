//! llama.cpp compatible REST and SSE completion endpoints.
//!
//! Enforces `docs/design/serve.md` §16.6, TODO L14.12, and `docs/design/llama_cpp_parity.md` §6.1 (`L137.F.1`):
//! modular submodules for llama.cpp completion, infill, props, tokenization, template/token counting,
//! slots, and wire DTOs.

#![forbid(unsafe_code)]

pub mod dto;

#[cfg(not(target_arch = "wasm32"))]
pub mod completion;
#[cfg(not(target_arch = "wasm32"))]
pub mod infill;
#[cfg(not(target_arch = "wasm32"))]
mod non_stream;
#[cfg(not(target_arch = "wasm32"))]
pub mod props;
#[cfg(not(target_arch = "wasm32"))]
pub mod router_lifecycle;
#[cfg(not(target_arch = "wasm32"))]
pub mod router_stream_control;
#[cfg(not(target_arch = "wasm32"))]
pub mod slots;
#[cfg(not(target_arch = "wasm32"))]
mod stream;
#[cfg(not(target_arch = "wasm32"))]
pub mod template_tokens;
#[cfg(not(target_arch = "wasm32"))]
pub mod tokenize;

#[cfg(not(target_arch = "wasm32"))]
pub use completion::{LlamaCppGenParams, handle_completion};
pub use dto::*;
#[cfg(not(target_arch = "wasm32"))]
pub use infill::{
    BuiltInfillPrompt, FimModelFamily, FimTokens, Infill, InfillExtraChunk, InfillRequest,
    build_infill_prompt, handle_infill,
};
#[cfg(not(target_arch = "wasm32"))]
pub use props::handle_props;
#[cfg(not(target_arch = "wasm32"))]
pub use router_lifecycle::{
    LoadedRouterModelEntry, ModelLifecycleEventKind, ModelLifecycleSseEvent, ModelsSseQuery,
    RouterModelLoadRequest, RouterModelLoadResponse, RouterModelUnloadRequest,
    RouterModelUnloadResponse, StreamControlAction, StreamControlRequest, StreamControlResponse,
    StreamLookupEntry, StreamLookupQuery, StreamLookupResponse, apply_stream_control_action,
    apply_stream_control_action_scoped, evict_router_model_for_state,
    handle_chat_completions_control, handle_models_load, handle_models_sse, handle_models_unload,
    handle_streams_lookup, loaded_router_models_for_state, lookup_stream_entry,
    lookup_stream_entry_scoped, mark_active_stream_completed, record_active_stream_started,
    record_active_stream_started_scoped, record_active_stream_tokens, register_controllable_stream,
    register_stream_alias, register_stream_alias_scoped, set_router_max_loaded_models_for_state,
    wait_if_stream_paused_or_cancelled, wait_if_stream_paused_or_cancelled_bounded,
    wrap_controlled_sse_response,
};
#[cfg(not(target_arch = "wasm32"))]
pub use slots::{
    SlotActionQuery, SlotActionRequest, SlotEraseResponse, SlotRestoreResponse, SlotRestoreTimings,
    SlotSaveResponse, SlotSaveTimings, handle_slot_action, handle_slots, resolve_slot_save_path,
    set_slot_save_dir_for_state, slot_save_dir_for_state, validate_slot_filename,
};
#[cfg(not(target_arch = "wasm32"))]
pub use template_tokens::{
    AnthropicCountTokensResponse, ApplyTemplateKwargs, ApplyTemplateRequest, ApplyTemplateResponse,
    InputTokensCountResponse, handle_apply_template, handle_chat_completions_input_tokens,
    handle_messages_count_tokens, handle_responses_input_tokens, render_apply_template,
};
#[cfg(not(target_arch = "wasm32"))]
pub use tokenize::{handle_detokenize, handle_tokenize};
