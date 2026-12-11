#![forbid(unsafe_code)]
//! Thin JSON-RPC translation layer for catalogue operations, delegating to [`flm_chat::domain_rpc`] (`L168.A.2`, `L181.A`).

use flm_chat::domain_rpc::{
    TurnRoutingDirectiveWire as DomainRoutingWire, classify_repo_compatibility_kind,
    resolve_model_context_window, serialize_turn_routing_directive,
};
use serde::{Deserialize, Serialize};

use super::run_domain_rpc_async;
use crate::{
    api::catalogue::{HubSearchQueryDto, ModelFitnessCandidateDto},
    domain_ffi_wire::{
        CatalogueInspectWireResponse, DeletedModelWireResponse, OsSystemModelEnabledWireResponse,
        RecommendedModelsWireResponse, TurnRoutingDirectiveWire,
    },
};

#[derive(Debug, Deserialize)]
struct CatalogueSearchRpcPayload {
    search: Option<String>,
    query: Option<String>,
    sort: Option<String>,
    modality: Option<String>,
    size_bucket: Option<String>,
    limit: Option<usize>,
    device_budget_mb: Option<u64>,
}

/// Executes a Hugging Face Hub search JSON request and returns the serialized model list (`L168.A.2`).
///
/// # Errors
/// Returns an error string if the JSON payload is invalid or the search fails.
pub fn handle_catalogue_search_rpc_json(payload: &str) -> Result<String, String> {
    let parsed: CatalogueSearchRpcPayload = serde_json::from_str(payload)
        .map_err(|e| format!("Invalid catalogue_search JSON payload: {e}"))?;
    let default_query = HubSearchQueryDto::default();
    let query = HubSearchQueryDto {
        search: parsed.search.or(parsed.query),
        sort: parsed.sort.unwrap_or(default_query.sort),
        modality: parsed.modality.unwrap_or(default_query.modality),
        size_bucket: parsed.size_bucket.unwrap_or(default_query.size_bucket),
        limit: parsed.limit.unwrap_or(default_query.limit),
        device_budget_mb: parsed
            .device_budget_mb
            .unwrap_or(default_query.device_budget_mb),
    };
    run_domain_rpc_async(async move {
        let results = crate::api::catalogue::search_huggingface_hub(query).await?;
        serde_json::to_string(&results).map_err(|e| e.to_string())
    })
}

#[derive(Debug, Deserialize)]
struct CatalogueInspectRpcPayload {
    repo_id: String,
}

/// Inspects repository compatibility for a Hugging Face repository ID or JSON payload (`L168.A.2`).
///
/// # Errors
/// Returns an error string if the payload is empty or invalid JSON.
pub fn handle_catalogue_inspect_rpc_json(payload: &str) -> Result<String, String> {
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        return Err("Catalogue inspect payload must not be empty".to_owned());
    }
    let repo_id = if trimmed.starts_with('{') {
        let parsed: CatalogueInspectRpcPayload = serde_json::from_str(trimmed)
            .map_err(|e| format!("Invalid catalogue_inspect JSON payload: {e}"))?;
        parsed.repo_id
    } else {
        trimmed.to_owned()
    };
    let (compatibility_kind, badge) = classify_repo_compatibility_kind(&repo_id);
    serde_json::to_string(&CatalogueInspectWireResponse {
        repo_id: &repo_id,
        compatibility_kind,
        compatibility_badge: badge,
    })
    .map_err(|e| e.to_string())
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum CatalogueRpcRequest {
    SetOsSystemModelEnabled {
        id: Option<String>,
        enabled: bool,
    },
    ParseTurnRoutingDirective {
        cloud_policy: Option<String>,
        pin_model_id: Option<String>,
        pin_tier: Option<String>,
    },
    EvaluateModelFitness {
        model_id: String,
        weight_bytes: u64,
        num_hidden_layers: Option<usize>,
        available_ram_bytes: u64,
    },
    RecommendModelsForRamBytes {
        candidates: Vec<ModelFitnessCandidateDto>,
        available_ram_bytes: u64,
    },
    InspectRepoCompatibility {
        repo_id: String,
    },
    ListModels,
    DeleteModel {
        id: String,
    },
    ResolveModelContextWindow {
        model_id: String,
    },
    RemoveRemoteCatalogueModel {
        id: String,
    },
}

#[derive(Serialize)]
struct ResolveModelContextWindowResponse {
    context_window: Option<u32>,
}

const fn map_routing_wire(wire: DomainRoutingWire<'_>) -> TurnRoutingDirectiveWire<'_> {
    match wire {
        DomainRoutingWire::PinModel { model_id } => TurnRoutingDirectiveWire::PinModel { model_id },
        DomainRoutingWire::PinTier { tier } => TurnRoutingDirectiveWire::PinTier { tier },
        DomainRoutingWire::SmartSchedule { cloud_policy } => {
            TurnRoutingDirectiveWire::SmartSchedule { cloud_policy }
        }
    }
}

/// Dispatches a JSON-encoded catalogue operation and returns the serialized JSON response (`L168.A.2`).
///
/// # Errors
/// Returns an error string if the JSON payload is invalid or the catalogue operation fails.
pub fn handle_catalogue_rpc_json(payload: &str) -> Result<String, String> {
    let request: CatalogueRpcRequest = serde_json::from_str(payload)
        .map_err(|e| format!("Invalid catalogue JSON payload: {e}"))?;
    match request {
        CatalogueRpcRequest::SetOsSystemModelEnabled { id, enabled } => {
            let model_id = id.unwrap_or_else(|| "os/system-default".to_owned());
            run_domain_rpc_async(async move {
                let updated =
                    crate::api::catalogue::set_os_system_model_enabled(model_id, enabled).await?;
                serde_json::to_string(&OsSystemModelEnabledWireResponse {
                    ok: true,
                    enabled: updated,
                })
                .map_err(|e| e.to_string())
            })
        }
        CatalogueRpcRequest::ParseTurnRoutingDirective {
            cloud_policy,
            pin_model_id,
            pin_tier,
        } => {
            let directive = crate::api::catalogue::parse_turn_routing_directive(
                cloud_policy,
                pin_model_id,
                pin_tier,
            )?;
            let wire = map_routing_wire(serialize_turn_routing_directive(&directive));
            serde_json::to_string(&wire).map_err(|e| e.to_string())
        }
        CatalogueRpcRequest::EvaluateModelFitness {
            model_id,
            weight_bytes,
            num_hidden_layers,
            available_ram_bytes,
        } => {
            let dto = crate::api::catalogue::evaluate_model_fitness(
                &model_id,
                weight_bytes,
                num_hidden_layers,
                available_ram_bytes,
            );
            serde_json::to_string(&dto).map_err(|e| e.to_string())
        }
        CatalogueRpcRequest::RecommendModelsForRamBytes {
            candidates,
            available_ram_bytes,
        } => {
            let models = crate::api::catalogue::recommend_models_for_ram_bytes(
                &candidates,
                available_ram_bytes,
            );
            serde_json::to_string(&RecommendedModelsWireResponse { models })
                .map_err(|e| e.to_string())
        }
        CatalogueRpcRequest::InspectRepoCompatibility { repo_id } => {
            handle_catalogue_inspect_rpc_json(&repo_id)
        }
        CatalogueRpcRequest::ListModels => run_domain_rpc_async(async move {
            let models = crate::api::model::list_models()
                .await
                .map_err(|e| e.to_string())?;
            serde_json::to_string(&models).map_err(|e| e.to_string())
        }),
        CatalogueRpcRequest::DeleteModel { id } => run_domain_rpc_async(async move {
            crate::api::model::delete_model(id)
                .await
                .map_err(|e| e.to_string())?;
            serde_json::to_string(&DeletedModelWireResponse { deleted: true })
                .map_err(|e| e.to_string())
        }),
        CatalogueRpcRequest::ResolveModelContextWindow { model_id } => {
            let local_max_ctx = match crate::state::get_app() {
                Ok(app) => app.config_snapshot().backends.local.max_context,
                Err(err) => {
                    tracing::trace!(error = %err, "get_app unavailable in ResolveModelContextWindow");
                    None
                }
            };
            let context_window = resolve_model_context_window(&model_id, local_max_ctx);
            serde_json::to_string(&ResolveModelContextWindowResponse { context_window })
                .map_err(|e| e.to_string())
        }
        CatalogueRpcRequest::RemoveRemoteCatalogueModel { id } => {
            run_domain_rpc_async(async move {
                let deleted = crate::api::catalogue::remove_remote_catalogue_model(id).await?;
                serde_json::to_string(&DeletedModelWireResponse { deleted })
                    .map_err(|e| e.to_string())
            })
        }
    }
}
