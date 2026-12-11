//! Production router over a runtime-backed engine, shared by the serve tests.
//!
//! Wires the engine the way `flm serve` does (`crates/flm-cli/src/cmd/serve.rs`): `Runtime::new`
//! with `RuntimeOptions::concurrent()` and a spill directory, then a `RuntimeBackend` carrying the
//! detected chat template style and model descriptor. A CPU device selects the CPU reference
//! path, as `flm serve --backend cpu` does.

use std::{path::Path, sync::Arc, time::Duration};

use flm_engine::device::{DevicePreference, select_compute_device};
use flm_runtime::{Runtime, RuntimeOptions};
use flm_serve::{
    AppState, InferenceBackend, RuntimeBackend, ServeConfig,
    backend::{ArchEvidence, ModelDescriptor, detect_chat_template_style},
    build_router,
};

/// Build the production router serving `model_dir` as `model_name` on the preferred device.
pub(crate) fn build_router_for(
    model_dir: &Path,
    model_name: &str,
    device: DevicePreference,
    spill_dir: &Path,
) -> Result<axum::Router, String> {
    let device =
        select_compute_device(device).map_err(|err| format!("create the device: {err}"))?;
    let engine = flm_engine::Engine::load(device, model_dir)
        .map_err(|err| format!("load {}: {err}", model_dir.display()))?;
    let loaded_arch = engine.model.spec().arch.as_str().to_owned();
    let style = detect_chat_template_style(
        model_dir,
        ArchEvidence {
            operator_override: None,
            loaded_arch: Some(&loaded_arch),
        },
    )
    .map_err(|err| format!("detect the chat template style: {err}"))?;
    let descriptor = ModelDescriptor::from_model_dir(model_dir)
        .map_err(|err| format!("read the model metadata: {err}"))?;

    let mut options = RuntimeOptions::concurrent();
    options.state_tiering.spill_dir = Some(spill_dir.to_path_buf());
    let runtime = Arc::new(
        Runtime::new(Arc::new(engine), options)
            .map_err(|err| format!("start the runtime: {err}"))?,
    );
    let backend: Arc<dyn InferenceBackend> = Arc::new(
        RuntimeBackend::new_with_model(Arc::clone(&runtime), model_name)
            .with_chat_template_style(style)
            .with_model_descriptor(descriptor)
            .with_prefix_ring_dir(spill_dir.to_path_buf()),
    );
    let config = ServeConfig {
        request_timeout: Duration::from_mins(10),
        ..ServeConfig::default()
    };
    let state = AppState::new(backend, config).with_runtime(runtime);
    Ok(build_router(Arc::new(state)))
}
