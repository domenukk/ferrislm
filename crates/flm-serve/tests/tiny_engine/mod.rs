//! Production router over the `flm-tiny` checkpoint (MLA `64/16` plus KDA layers) on the CPU
//! reference device, shared by the `L149` serve tests.
//!
//! Builds on `support/real_engine.rs`, which the including test declares as `mod real_engine`.

use std::path::Path;

use flm_engine::device::DevicePreference;

use crate::real_engine::build_router_for;

/// Model name the router advertises: the checkpoint directory name.
pub(crate) const MODEL_NAME: &str = "flm-tiny";
/// Checkpoint root, relative to this crate's manifest directory.
const MODELS_DIR_FROM_MANIFEST: &str = "../../models";

/// Build the production router over a runtime-backed `flm-tiny` engine.
pub(crate) fn build_real_engine_router(spill_dir: &Path) -> Result<axum::Router, String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(MODELS_DIR_FROM_MANIFEST)
        .join(MODEL_NAME);
    build_router_for(&dir, MODEL_NAME, DevicePreference::Cpu, spill_dir)
}
