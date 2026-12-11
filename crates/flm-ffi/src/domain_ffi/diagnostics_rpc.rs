#![forbid(unsafe_code)]
//! Thin JSON-RPC translation layer for diagnostics and telemetry, delegating to [`flm_chat::domain_rpc`] (`L168.A.2`, `L181.A`).

use flm_chat::domain_rpc::{
    WireCapacityDto, WireCapacityResponse as DomainCapacityResp, WireLedgerDto,
    inspect_context_drilldown_or_baseline, inspect_context_report_or_baseline,
    ledger_to_wire_response,
};
use flm_common::model_card::TokenCount;
use serde::Deserialize;

use super::run_domain_rpc_async;
use crate::domain_ffi_wire::{
    ContextHudLabelWireResponse, ContextLedgerWireResponse, CountTokensWireResponse,
    SystemTelemetryWireResponse, WireCapacityResponse, WireZoneUsageResponse,
};

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum DiagnosticsRpcRequest {
    CountTokens {
        text: String,
    },
    MeasureConversationContextLedger {
        capacity: WireCapacityDto,
        system_prompt: Option<String>,
        tool_schemas: Option<String>,
        skill_catalog: Option<String>,
        workspace_and_memories: Option<String>,
        conversation_text: Option<String>,
        attachment_spans: Option<Vec<u32>>,
    },
    RenderContextHudLabel {
        ledger: WireLedgerDto,
    },
    CaptureLastRenderedPromptDiagnostic,
    CaptureLastSubmittedSamplingDiagnostic,
    GetHostHardwareInfo,
    RunSystemDiagnostics,
    SystemTelemetry,
    InspectContextReport {
        conv_id: Option<String>,
        max_context_tokens: Option<u32>,
        supports_tools: Option<bool>,
    },
    InspectContextDrilldown {
        conv_id: Option<String>,
        target: String,
        max_context_tokens: Option<u32>,
        supports_tools: Option<bool>,
    },
}

/// Serializes the combined host hardware probe and system telemetry snapshot (`L168.A.2`).
///
/// # Errors
/// Returns an error string if JSON serialization fails.
pub fn handle_system_telemetry_json() -> Result<String, String> {
    let probe = crate::api::hardware_probe::probe_hardware();
    let hw = crate::api::diagnostics::get_host_hardware_info();
    serde_json::to_string(&SystemTelemetryWireResponse {
        total_memory_bytes: hw.total_ram_bytes,
        available_memory_bytes: hw.available_ram_bytes,
        available_ram_mib: probe.available_ram_mib,
        available_vram_mib: probe.available_vram_mib,
        cpu_model: hw.cpu_model,
        cpu_cores: hw.cpu_cores,
        gpu_or_npu_name: hw.gpu_name,
        vulkan_available: hw.has_vulkan,
        recommended_model_preset: probe.recommended_model_preset,
        hardware_tier: probe.hardware_tier,
    })
    .map_err(|e| e.to_string())
}

/// Serializes the full [`crate::api::diagnostics::SystemDiagnosticsDto`] report (`L168.A.2`).
///
/// # Errors
/// Returns an error string if JSON serialization fails.
pub fn handle_system_diagnostics_json() -> Result<String, String> {
    let diag = crate::api::diagnostics::run_system_diagnostics();
    serde_json::to_string(&diag).map_err(|e| e.to_string())
}

/// Dispatches a JSON-encoded diagnostics request and returns the serialized JSON response (`L168.A.2`).
///
/// # Errors
/// Returns an error string if the JSON payload is invalid or serialization fails.
pub fn handle_diagnostics_rpc_json(payload: &str) -> Result<String, String> {
    let request: DiagnosticsRpcRequest = serde_json::from_str(payload)
        .map_err(|e| format!("Invalid diagnostics JSON payload: {e}"))?;
    match request {
        DiagnosticsRpcRequest::CountTokens { text } => {
            let tokens = crate::api::diagnostics::count_tokens(&text);
            serde_json::to_string(&CountTokensWireResponse { tokens }).map_err(|e| e.to_string())
        }
        DiagnosticsRpcRequest::MeasureConversationContextLedger {
            capacity,
            system_prompt,
            tool_schemas,
            skill_catalog,
            workspace_and_memories,
            conversation_text,
            attachment_spans,
        } => {
            let sys = system_prompt.unwrap_or_else(String::new);
            let tools = tool_schemas.unwrap_or_else(String::new);
            let skills = skill_catalog.unwrap_or_else(String::new);
            let ws = workspace_and_memories.unwrap_or_else(String::new);
            let conv = conversation_text.unwrap_or_else(String::new);
            let spans: Vec<TokenCount> = match attachment_spans {
                Some(v) => v.into_iter().map(TokenCount::new).collect(),
                None => Vec::new(),
            };
            let ledger = crate::api::diagnostics::measure_conversation_context_ledger(
                capacity.into_capacity(),
                &sys,
                &tools,
                &skills,
                &ws,
                &conv,
                &spans,
            );
            let domain_resp = ledger_to_wire_response(&ledger);
            let cap = match domain_resp.capacity {
                DomainCapacityResp::Known { value } => WireCapacityResponse::Known { value },
                DomainCapacityResp::Unavailable { reason } => {
                    WireCapacityResponse::Unavailable { reason }
                }
            };
            let zones = domain_resp
                .zones
                .into_iter()
                .map(|z| WireZoneUsageResponse {
                    zone: z.zone,
                    tokens: z.tokens,
                    cached_in_zone0: z.cached_in_zone0,
                })
                .collect();
            serde_json::to_string(&ContextLedgerWireResponse {
                capacity: cap,
                zones,
                used: domain_resp.used,
            })
            .map_err(|e| e.to_string())
        }
        DiagnosticsRpcRequest::RenderContextHudLabel { ledger } => {
            let label = crate::api::diagnostics::render_context_hud_label(&ledger.into_ledger());
            serde_json::to_string(&ContextHudLabelWireResponse { label }).map_err(|e| e.to_string())
        }
        DiagnosticsRpcRequest::CaptureLastRenderedPromptDiagnostic => {
            let diag = crate::api::diagnostics::capture_last_rendered_prompt_diagnostic();
            serde_json::to_string(&diag).map_err(|e| e.to_string())
        }
        DiagnosticsRpcRequest::CaptureLastSubmittedSamplingDiagnostic => {
            let diag = crate::api::diagnostics::capture_last_submitted_sampling_diagnostic();
            serde_json::to_string(&diag).map_err(|e| e.to_string())
        }
        DiagnosticsRpcRequest::GetHostHardwareInfo => {
            let hw = crate::api::diagnostics::get_host_hardware_info();
            serde_json::to_string(&hw).map_err(|e| e.to_string())
        }
        DiagnosticsRpcRequest::RunSystemDiagnostics => handle_system_diagnostics_json(),
        DiagnosticsRpcRequest::SystemTelemetry => handle_system_telemetry_json(),
        DiagnosticsRpcRequest::InspectContextReport {
            conv_id,
            max_context_tokens,
            supports_tools,
        } => run_domain_rpc_async(async move {
            let app_opt = match crate::get_app() {
                Ok(app) => Some(app),
                Err(err) => {
                    tracing::debug!(error = %err, "get_app unavailable in InspectContextReport");
                    None
                }
            };
            let report = inspect_context_report_or_baseline(
                app_opt.as_deref(),
                conv_id.as_deref(),
                max_context_tokens,
                supports_tools,
            )
            .await;
            serde_json::to_string(&report).map_err(|e| e.to_string())
        }),
        DiagnosticsRpcRequest::InspectContextDrilldown {
            conv_id,
            target,
            max_context_tokens,
            supports_tools,
        } => run_domain_rpc_async(async move {
            let app_opt = match crate::get_app() {
                Ok(app) => Some(app),
                Err(err) => {
                    tracing::debug!(error = %err, "get_app unavailable in InspectContextDrilldown");
                    None
                }
            };
            let detail = inspect_context_drilldown_or_baseline(
                app_opt.as_deref(),
                conv_id.as_deref(),
                &target,
                max_context_tokens,
                supports_tools,
            )
            .await;
            serde_json::to_string(&detail).map_err(|e| e.to_string())
        }),
    }
}
