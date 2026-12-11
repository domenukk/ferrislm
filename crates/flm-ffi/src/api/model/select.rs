#![forbid(unsafe_code)]
//! Model selection and eager background mounting API.

use std::sync::Arc;

use flm_chat::ChatError;

use crate::state::{get_app, run_boundary_async};

/// Global flag for Gate R adversarial verification of eager model mounting on selection (`L153.E.2`).
pub static GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Selects and eagerly mounts a model in the background (`L153.E.2`).
///
/// # Errors
/// Returns [`ChatError`] if the app is not initialized or the model cannot be found.
pub async fn select_model(model_id: String) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let selection_gen = crate::mount::next_model_selection_generation();
        if crate::mount::looks_like_local_disk_path(&model_id) {
            let (mount_path, _bytes) = crate::mount::validate_local_disk_checkpoint(&model_id)?;
            if !GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT.load(std::sync::atomic::Ordering::Relaxed) {
                Box::pin(crate::mount::mount_local_model_dir_with_generation(
                    &app,
                    mount_path.clone(),
                    crate::mount::LocalMountOrigin::Explicit,
                    Some(selection_gen),
                ))
                .await?;
            }
            let selected_key = mount_path.to_string_lossy().into_owned();
            app.set_default_preset_model(&selected_key).await;
            return Ok(());
        }
        app.set_default_preset_model(&model_id).await;
        if !GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT.load(std::sync::atomic::Ordering::Relaxed) {
            if crate::mount::resolve_explicit_local_selector(&app, &model_id)
                .await
                .is_some()
            {
                let app_clone = Arc::clone(&app);
                let explicit_input =
                    flm_chat::UserInput::text(String::new()).with_model_override(model_id);
                tokio::spawn(async move {
                    crate::mount::ensure_target_model_mounted_with_generation(
                        &app_clone,
                        None,
                        Some(&explicit_input),
                        crate::mount::LocalMountOrigin::Explicit,
                        Some(selection_gen),
                    )
                    .await;
                });
            } else if crate::mount::is_auto_routing_selector(&model_id) {
                if !crate::mount::is_remote_execution_or_routing_active(&app) {
                    let app_clone = Arc::clone(&app);
                    tokio::spawn(async move {
                        crate::mount::ensure_ready_model_mounted_with_origin(
                            &app_clone,
                            crate::mount::LocalMountOrigin::BackgroundAuto,
                        )
                        .await;
                    });
                }
            } else {
                let target_id =
                    crate::mount::resolve_explicit_tier_or_remote_target_id(&app, &model_id);
                if !target_id.is_empty() {
                    crate::mount::mount_explicit_tier_target_serialized(
                        &app,
                        &target_id,
                        Some(selection_gen),
                    )
                    .await;
                }
            }
        }
        Ok(())
    })
    .await
}
