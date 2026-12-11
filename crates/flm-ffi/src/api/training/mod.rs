//! FFI boundary for On-Device Training, Teacher-Student Distillation, Pre-Training & `LoRA` Fine-Tuning.
#![forbid(unsafe_code)]

use serde::Deserialize;

pub mod lora;
pub mod studio;

pub use lora::*;
pub use studio::*;

#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum TrainingRpcPayload {
    Wrapped(TrainingRpcWrappedRequest),
    Flat(TrainingRpcFlatRequest),
}

#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum TrainingRpcWrappedRequest {
    PlanTrainingStudioJob { req: TrainingStudioJobRequestDto },
    StartTrainingStudioJob { req: TrainingStudioJobRequestDto },
    PlanLoraFinetune { req: LoraFinetuneRequestDto },
    StartLoraFinetuneJob { req: LoraFinetuneRequestDto },
}

#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum TrainingRpcFlatRequest {
    PlanTrainingStudioJob(TrainingStudioJobRequestDto),
    StartTrainingStudioJob(TrainingStudioJobRequestDto),
    PlanLoraFinetune(LoraFinetuneRequestDto),
    StartLoraFinetuneJob(LoraFinetuneRequestDto),
}

/// Dispatches a JSON-encoded training studio or `LoRA` fine-tune request and returns the serialized JSON response (`L168.A.2`).
///
/// # Errors
/// Returns an error string if the JSON payload is invalid or planning/starting the job fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn handle_training_rpc_json(payload: &str) -> Result<String, String> {
    let parsed: TrainingRpcPayload =
        serde_json::from_str(payload).map_err(|e| format!("Invalid training JSON payload: {e}"))?;
    match parsed {
        TrainingRpcPayload::Wrapped(TrainingRpcWrappedRequest::PlanTrainingStudioJob { req })
        | TrainingRpcPayload::Flat(TrainingRpcFlatRequest::PlanTrainingStudioJob(req)) => {
            let plan = plan_training_studio_job(req)?;
            serde_json::to_string(&plan).map_err(|e| e.to_string())
        }
        TrainingRpcPayload::Wrapped(TrainingRpcWrappedRequest::StartTrainingStudioJob { req })
        | TrainingRpcPayload::Flat(TrainingRpcFlatRequest::StartTrainingStudioJob(req)) => {
            crate::domain_ffi::run_domain_rpc_async(async move {
                let receipt = start_training_studio_job(req).await?;
                serde_json::to_string(&receipt).map_err(|e| e.to_string())
            })
        }
        TrainingRpcPayload::Wrapped(TrainingRpcWrappedRequest::PlanLoraFinetune { req })
        | TrainingRpcPayload::Flat(TrainingRpcFlatRequest::PlanLoraFinetune(req)) => {
            let plan = plan_lora_finetune(req)?;
            serde_json::to_string(&plan).map_err(|e| e.to_string())
        }
        TrainingRpcPayload::Wrapped(TrainingRpcWrappedRequest::StartLoraFinetuneJob { req })
        | TrainingRpcPayload::Flat(TrainingRpcFlatRequest::StartLoraFinetuneJob(req)) => {
            crate::domain_ffi::run_domain_rpc_async(async move {
                let receipt = start_lora_finetune_job(req).await?;
                serde_json::to_string(&receipt).map_err(|e| e.to_string())
            })
        }
    }
}
