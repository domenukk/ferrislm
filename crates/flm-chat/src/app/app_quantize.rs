//! `ChatApp::quantize_model` (`L74.B.1`) and `ChatApp::finetune` / adapter management (`L74.D.4`,
//! `docs/design/training_and_quant.md` §3.7, §4.9).

#[cfg(feature = "train")]
use std::path::Path;

#[cfg(feature = "train")]
use flm_common::resource_plan::{Admission, RamBudgetClass};
use flm_quant::{
    QuantizeJobReceipt, QuantizeJobRequest, QuantizePlanOutcome, plan_quantize_checkpoint,
    quantize_checkpoint,
};
#[cfg(feature = "train")]
pub use flm_train::{
    AdapterCatalogEntry, BatteryStatus, ConversationAdapterStore, DevicePauseReason,
    DeviceStatusPolicy, DeviceStatusSnapshot, ExecutionControlHandle, ExecutionState,
    FinetuneJobReceipt, FinetuneJobRequest, FinetuneJobStatus, JobError, JobResourceLimits,
    StepBoundaryDecision, list_adapters_in_dir, plan_and_admit_job_for_class, plan_finetune_job,
    run_finetune_job, run_finetune_job_controlled, run_finetune_job_controlled_with_device,
};

use crate::{app::ChatApp, error::ChatError};

impl ChatApp {
    /// Compute the pre-flight header-only resource plan for a checkpoint quantization job (`L74.B.1`).
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] if header parsing or policy validation fails.
    pub fn plan_quantize_model(
        &self,
        req: &QuantizeJobRequest,
    ) -> Result<QuantizePlanOutcome, ChatError> {
        plan_quantize_checkpoint(req).map_err(|e| ChatError::Internal {
            details: format!("plan_quantize_model failed: {e}"),
        })
    }

    /// Execute the streaming checkpoint quantization pipeline (`L74.B.1`, `L80.H.7`).
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] if admission is refused, quantization fails, or pre-rename verification fails.
    pub fn quantize_model(
        &self,
        req: &QuantizeJobRequest,
    ) -> Result<QuantizeJobReceipt, ChatError> {
        self.emit_operation_progress(crate::events::OperationProgress::new(
            crate::events::OperationKind::Quantize,
            1,
            3,
            crate::events::OperationStage::Validating,
        ));
        self.emit_operation_progress(crate::events::OperationProgress::new(
            crate::events::OperationKind::Quantize,
            2,
            3,
            crate::events::OperationStage::Repacking,
        ));
        match quantize_checkpoint(req) {
            Ok(receipt) => {
                self.emit_operation_progress(crate::events::OperationProgress::new(
                    crate::events::OperationKind::Quantize,
                    3,
                    3,
                    crate::events::OperationStage::Completed,
                ));
                Ok(receipt)
            }
            Err(e) => {
                let details = format!("quantize_model failed: {e}");
                self.emit_operation_progress(crate::events::OperationProgress::new(
                    crate::events::OperationKind::Quantize,
                    2,
                    3,
                    crate::events::OperationStage::Failed {
                        reason: details.clone(),
                    },
                ));
                Err(ChatError::Internal { details })
            }
        }
    }
}

#[cfg(feature = "train")]
impl ChatApp {
    /// Compute the pre-flight header-only [`Admission`] for an `ExecutionClass::TrainLora` `QLoRA` fine-tuning job (`L74.D.4`).
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] if header parsing fails.
    pub fn plan_finetune(&self, req: &FinetuneJobRequest) -> Result<Admission, ChatError> {
        plan_finetune_job(req).map_err(|e| ChatError::Internal {
            details: format!("plan_finetune failed: {e}"),
        })
    }

    /// Compute the pre-flight [`Admission`] for a fine-tuning job under an explicit [`RamBudgetClass`] (`L74.0.3`, `docs/design/training_and_quant.md` §2.4).
    ///
    /// When `budget_class == RamBudgetClass::BackgroundService`, returns `Admission::Refused { reason: RefusalReason::BackgroundServiceForbidden, .. }`.
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] if header parsing fails.
    pub fn plan_finetune_for_budget_class(
        &self,
        req: &FinetuneJobRequest,
        budget_class: RamBudgetClass,
    ) -> Result<Admission, ChatError> {
        let mut req_copy = req.clone();
        if budget_class == RamBudgetClass::BackgroundService {
            req_copy.is_background_service = true;
        }
        plan_finetune_job(&req_copy).map_err(|e| ChatError::Internal {
            details: format!("plan_finetune_for_budget_class failed: {e}"),
        })
    }

    /// Run a durable `ExecutionClass::TrainLora` `QLoRA` fine-tuning job with step checkpointing, pause, and `--resume` recovery (`L74.D.4`).
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] if admission is refused or a resource cap is exceeded.
    pub fn finetune(&self, req: &FinetuneJobRequest) -> Result<FinetuneJobReceipt, ChatError> {
        let device = match flm_engine::device::select_compute_device(
            flm_engine::device::DevicePreference::Auto,
        ) {
            Ok(dev)
                if flm_engine::device::backend_kind_of(dev.as_ref())
                    != flm_engine::device::DeviceBackendKind::Cpu =>
            {
                Some(dev)
            }
            Ok(_cpu_dev) => {
                tracing::debug!("Auto-selected CpuDevice for ChatApp finetune; using CPU trainer");
                None
            }
            Err(err) => {
                tracing::debug!(error = %err, "ComputeDevice unavailable for ChatApp finetune; falling back to CPU trainer");
                None
            }
        };
        run_finetune_job_controlled_with_device(req, None, None, None, device.as_ref()).map_err(
            |e| ChatError::Internal {
                details: format!("finetune failed: {e}"),
            },
        )
    }

    /// Run a durable `ExecutionClass::TrainLora` `QLoRA` fine-tuning job governed by an [`ExecutionControlHandle`] watchdog (`L74.0.2`)
    /// and a step-boundary [`DeviceStatusPolicy`] (`L74.0.3`, `docs/design/training_and_quant.md` §2.4).
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] if admission is refused or a resource cap is exceeded.
    pub fn finetune_with_device_policy(
        &self,
        req: &FinetuneJobRequest,
        control_handle: Option<&ExecutionControlHandle>,
        policy: &DeviceStatusPolicy,
        status_per_step: &[DeviceStatusSnapshot],
    ) -> Result<FinetuneJobReceipt, ChatError> {
        let device = match flm_engine::device::select_compute_device(
            flm_engine::device::DevicePreference::Auto,
        ) {
            Ok(dev)
                if flm_engine::device::backend_kind_of(dev.as_ref())
                    != flm_engine::device::DeviceBackendKind::Cpu =>
            {
                Some(dev)
            }
            Ok(_cpu_dev) => {
                tracing::debug!(
                    "Auto-selected CpuDevice for ChatApp finetune_with_device_policy; using CPU trainer"
                );
                None
            }
            Err(err) => {
                tracing::debug!(error = %err, "ComputeDevice unavailable for ChatApp finetune_with_device_policy; falling back to CPU trainer");
                None
            }
        };
        run_finetune_job_controlled_with_device(
            req,
            control_handle,
            Some(policy),
            Some(status_per_step),
            device.as_ref(),
        )
        .map_err(|e| ChatError::Internal {
            details: format!("finetune_with_device_policy failed: {e}"),
        })
    }

    /// List installed PEFT and legacy `LoRA` adapters in `adapters_dir` (`L74.D.4`).
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] if reading the directory fails.
    pub fn list_adapters(
        &self,
        adapters_dir: &Path,
    ) -> Result<Vec<AdapterCatalogEntry>, ChatError> {
        list_adapters_in_dir(adapters_dir).map_err(|e| ChatError::Internal {
            details: format!("list_adapters failed: {e}"),
        })
    }

    /// Activate an adapter for `conversation_id` and persist the mapping in `store_dir` (`L74.D.4`, §4.9).
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] if the adapter cannot be loaded or saved.
    pub fn activate_adapter(
        &self,
        store_dir: &Path,
        conversation_id: &str,
        adapter_path: &Path,
    ) -> Result<AdapterCatalogEntry, ChatError> {
        let mut store = ConversationAdapterStore::load_from_dir(store_dir).map_err(|e| {
            ChatError::Internal {
                details: format!("load adapter store: {e}"),
            }
        })?;
        let entry =
            store
                .activate(conversation_id, adapter_path)
                .map_err(|e| ChatError::Internal {
                    details: format!("activate adapter: {e}"),
                })?;
        store
            .save_to_dir(store_dir)
            .map_err(|e| ChatError::Internal {
                details: format!("save adapter store: {e}"),
            })?;
        Ok(entry)
    }

    /// Deactivate any active adapter for `conversation_id` in `store_dir` (`L74.D.4`, §4.9).
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] if persisting the store fails.
    pub fn deactivate_adapter(
        &self,
        store_dir: &Path,
        conversation_id: &str,
    ) -> Result<Option<AdapterCatalogEntry>, ChatError> {
        let mut store = ConversationAdapterStore::load_from_dir(store_dir).map_err(|e| {
            ChatError::Internal {
                details: format!("load adapter store: {e}"),
            }
        })?;
        let removed = store.deactivate(conversation_id);
        store
            .save_to_dir(store_dir)
            .map_err(|e| ChatError::Internal {
                details: format!("save adapter store: {e}"),
            })?;
        Ok(removed)
    }
}
