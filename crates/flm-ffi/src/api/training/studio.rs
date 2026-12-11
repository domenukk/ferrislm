//! Thin FFI boundary for the On-Device Training, Post-Training & Teacher-Student Studio (`L119.B.4`, `L181.A`).
#![forbid(unsafe_code)]

use std::path::PathBuf;

use flm_common::{policy::DeviceProfile, resource_plan::ArchiveHeaderSummary};
#[flutter_rust_bridge::frb(ignore)]
pub use flm_train::studio::{
    StudioEnvironment, TrainingStudioError, TrainingStudioJobReceiptDto,
    TrainingStudioJobRequestDto, TrainingStudioPlanDto, TrainingStudioWorkflowKind,
    compute_teacher_bytes_per_position,
};

pub use crate::names::{
    DEFAULT_STUDIO_HOST_BUDGET_BYTES, DEFAULT_STUDIO_ROLLOUT_POSITIONS,
    DEFAULT_STUDIO_SCRATCH_DISK_BYTES,
};

#[cfg(not(target_arch = "wasm32"))]
fn active_training_compute_device() -> Option<std::sync::Arc<dyn gpu_compute::ComputeDevice>> {
    match crate::mount::shared_compute_device() {
        Ok(device) => Some(device),
        Err(err) => {
            tracing::debug!(
                target: crate::names::TARGET_FLM_FFI,
                error = %err,
                "shared GPU ComputeDevice unavailable in Training Studio; running host trainer"
            );
            None
        }
    }
}

#[cfg(target_arch = "wasm32")]
const fn active_training_compute_device() -> Option<std::sync::Arc<dyn gpu_compute::ComputeDevice>>
{
    None
}

pub(crate) fn current_studio_environment() -> StudioEnvironment {
    let (workdir, store_dir) = match crate::state::get_app() {
        Ok(app) => (Some(app.workdir()), Some(app.store_dir().to_path_buf())),
        Err(err) => {
            tracing::trace!(error = %err, "get_app not initialized when building StudioEnvironment");
            (None, None)
        }
    };
    StudioEnvironment {
        workdir,
        store_dir,
        mounted_model_dir: crate::state::get_mounted_model_dir(),
        compute_device: active_training_compute_device(),
    }
}

pub(crate) fn resolve_existing_checkpoint_path(checkpoint_hint: Option<&str>) -> Option<PathBuf> {
    let env = current_studio_environment();
    flm_train::studio::resolve_existing_checkpoint_path_with_env(checkpoint_hint, &env)
}

pub(crate) fn resolve_existing_dataset_path(dataset_hint: &str) -> Option<PathBuf> {
    let env = current_studio_environment();
    flm_train::studio::resolve_existing_dataset_path_with_env(dataset_hint, &env)
}

pub(crate) fn build_studio_device_and_header(
    host_budget: u64,
    checkpoint_path: Option<&str>,
) -> Result<(DeviceProfile, ArchiveHeaderSummary), TrainingStudioError> {
    let env = current_studio_environment();
    let (profile, ckpt) = flm_train::studio::build_studio_device_and_header_with_env(
        Some(host_budget),
        checkpoint_path,
        &env,
    )?;
    Ok((profile, ckpt.header))
}

pub(crate) fn execute_finetune_request(
    base_checkpoint_path: PathBuf,
    dataset_path: PathBuf,
    output_adapter_dir: PathBuf,
    hyperparams: (usize, f32, usize, usize, f32),
    device_profile: DeviceProfile,
    available_scratch_disk_bytes: u64,
) -> Result<flm_train::FinetuneJobReceipt, String> {
    let env = current_studio_environment();
    flm_train::studio::execute_studio_finetune_with_env(
        base_checkpoint_path,
        dataset_path,
        output_adapter_dir,
        hyperparams,
        device_profile,
        available_scratch_disk_bytes,
        &env,
    )
}

/// Compute the pre-flight [`TrainingStudioPlanDto`] for any of the four `ModelTrainingStudioSheet` workflows (`L119.B.4`, `L181.A`).
///
/// # Errors
/// Returns an error string if `workflow` or `pretrain_arch` is invalid, `teacher_top_k == 0`,
/// or any required checkpoint is missing or malformed on disk.
#[flutter_rust_bridge::frb(ignore)]
pub fn plan_training_studio_job(
    req: TrainingStudioJobRequestDto,
) -> Result<TrainingStudioPlanDto, String> {
    let env = current_studio_environment();
    flm_train::studio::plan_training_studio_job_with_env(&req, &env).map_err(|e| e.to_string())
}

/// Start an on-device training or distillation job from `ModelTrainingStudioSheet` (`L119.B.4`, `L166.A.3`, `L181.A`).
///
/// # Errors
/// Returns an error string if the resource plan is refused, inputs are missing, or training fails.
#[flutter_rust_bridge::frb(ignore)]
pub async fn start_training_studio_job(
    req: TrainingStudioJobRequestDto,
) -> Result<TrainingStudioJobReceiptDto, String> {
    let env = current_studio_environment();
    flm_train::studio::start_training_studio_job_with_env(req, &env)
}
