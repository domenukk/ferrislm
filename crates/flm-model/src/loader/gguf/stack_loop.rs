//! GGUF metadata of weight-shared looped layer stacks (`nanbeige`).

use flm_common::{ArchId, ModelSpec};

use super::config::{GgufMetaMap, meta_bool_opt, meta_usize_opt};
use crate::arch::nanbeige::{KEY_NUM_LOOPS, KEY_SKIP_LOOP_FINAL_NORM, attach_full_stack_loop};

/// Attach the looped layer stack described by `{arch}.num_loops` to `spec`.
///
/// # Errors
/// Returns [`flm_common::Error`] if the loop keys are missing or malformed.
pub(super) fn attach_gguf_stack_loop(
    arch: &str,
    meta: &GgufMetaMap,
    spec: &mut ModelSpec,
) -> flm_common::Result<()> {
    if spec.arch != ArchId::NANBEIGE {
        return Ok(());
    }
    let num_loops = meta_usize_opt(meta, arch, KEY_NUM_LOOPS)?.ok_or_else(|| {
        flm_common::Error::Config(format!("missing GGUF metadata '{arch}.{KEY_NUM_LOOPS}'"))
    })?;
    let skip = meta_bool_opt(meta, arch, KEY_SKIP_LOOP_FINAL_NORM)?.unwrap_or(false);
    attach_full_stack_loop(spec, num_loops, skip)
}
