//! Inference backend implementations and runtime scheduler bridges (`FLM-SERVE-1`, `L76.F.6`).

#![forbid(unsafe_code)]

#[cfg(not(target_arch = "wasm32"))]
pub mod backend;
#[cfg(not(target_arch = "wasm32"))]
pub mod checkpoint;
#[cfg(not(target_arch = "wasm32"))]
pub mod chunk_cache;
pub mod descriptor;
#[cfg(not(target_arch = "wasm32"))]
pub mod lora_cache;
#[cfg(not(target_arch = "wasm32"))]
mod runtime_generation;
#[cfg(not(target_arch = "wasm32"))]
pub mod sampler_exec;
#[cfg(not(target_arch = "wasm32"))]
mod session_turn;
pub mod template;

#[cfg(not(target_arch = "wasm32"))]
pub use backend::RuntimeBackend;
#[cfg(not(target_arch = "wasm32"))]
pub use checkpoint::RollingCheckpointWriteReport;
#[cfg(not(target_arch = "wasm32"))]
pub use chunk_cache::{ChunkCache, ChunkReuseMatch};
pub use descriptor::{
    ManifestEntry, ModelDescriptor, ModelDescriptorError, ModelDigest, ModelFormat,
};
#[cfg(not(target_arch = "wasm32"))]
pub use lora_cache::{
    AdapterCacheKey, RollingCheckpointWriteStats, convert_serve_tools_to_scoped_arc,
};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use runtime_generation::f64_to_f32_lossy;
#[cfg(not(target_arch = "wasm32"))]
pub use sampler_exec::{
    ActiveLoraContext, EngineSamplerRun, active_lora_context, active_sampling_params,
    active_schema_constraint, active_tenant_scope, clear_current_turn_prefilled_tokens,
    clear_current_turn_sample_outputs, clear_recorded_decode_batches,
    enqueue_request_into_decode_wave, flush_pending_adapter_decode_wave,
    has_active_lora_for_request, record_current_turn_prefilled_tokens, recorded_decode_batches,
    requires_direct_sampler_chain, take_current_turn_prefilled_tokens,
    take_current_turn_sample_outputs, with_active_lora_context, with_active_sampling_params,
    with_active_schema_constraint, with_active_tenant_scope,
};
pub use template::{
    ChatTemplateDetectError, ChatTemplateStyle, ChatTemplateStyleError, detect_chat_template_style,
};
