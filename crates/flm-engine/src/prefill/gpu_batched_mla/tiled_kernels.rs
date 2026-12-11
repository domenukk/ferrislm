//! Cached `TILE_Q = 4` Q-tiled `FlashAttention` MLA prefill pipelines (`L188.D`).
//!
//! Compiles and caches the `TILE_Q = 4` (`Br = 4`) specializations of
//! `mla_prefill_absorbed.tmpl.wgsl` per device via `embedded_spirv::resolve_kernel_spec`,
//! sharing each loaded KV-cache / expanded-KV tile across `4` query rows.

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::{Error, Result};
use flm_ops::kernels::{
    mla::{
        ID_KV_B_PROJ, ID_MLA_PREFILL_ABSORBED, ID_MLA_PREFILL_EXPANDED, MLA_KV_LORA_RANK,
        MLA_NUM_HEADS, MLA_QK_NOPE_DIM, MLA_QK_ROPE_DIM, MLA_V_HEAD_DIM, MLA_WORKGROUP_SIZE,
    },
    mla_prefill_absorbed::ID_MLA_PREFILL_ABSORBED_Q4,
};
use gpu_compute::{ComputeDevice, ComputeKernel};

/// Query tile height (`Br`) shared across each KV tile in GPU batched MLA prefill (`L188.D`).
pub(super) const MLA_PREFILL_TILE_Q: u32 = 4;

const MLA_PREFILL_ABSORBED_ENTRY: &str = "mla_prefill_absorbed_kernel";
const MLA_PREFILL_ABSORBED_Q4_ENTRY: &str = "mla_prefill_absorbed_q4_kernel";
const MLA_KV_B_PROJ_ENTRY: &str = "kv_b_proj_kernel";
const MLA_PREFILL_EXPANDED_ENTRY: &str = "mla_prefill_expanded_kernel";
const MLA_MIN_SUBGROUP_SIZE: u32 = 16;

const ERR_DENSE_CACHE_POISONED: &str = "MLA tiled dense kernel cache poisoned";
const ERR_Q4_CACHE_POISONED: &str = "MLA tiled Q4 kernel cache poisoned";
const ERR_STD_DIM_OVERFLOW: &str = "MLA standard dimension overflows u32";

/// Compiled `TILE_Q = 4` dense MLA prefill kernels (`absorbed`, `kv_b_proj`, `expanded`).
#[derive(Clone)]
pub(super) struct MlaTiledDenseKernels {
    pub(super) prefill_absorbed: Arc<dyn ComputeKernel>,
    pub(super) kv_b_proj: Arc<dyn ComputeKernel>,
    pub(super) prefill_expanded: Arc<dyn ComputeKernel>,
}

struct CachedDenseEntry {
    device: Weak<dyn ComputeDevice>,
    kernels: MlaTiledDenseKernels,
}

struct CachedQ4Entry {
    device: Weak<dyn ComputeDevice>,
    kernel: Arc<dyn ComputeKernel>,
}

fn device_supports_mla_subgroups(device: &dyn ComputeDevice) -> bool {
    let caps = device.caps();
    let sg = caps.effective_subgroup_size();
    device
        .as_any()
        .downcast_ref::<flm_ops::CpuDevice>()
        .is_none()
        && caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && sg >= MLA_MIN_SUBGROUP_SIZE
}

fn std_u32(val: usize) -> Result<u32> {
    u32::try_from(val).map_err(|e| Error::InvalidShape(format!("{ERR_STD_DIM_OVERFLOW}: {e}")))
}

fn build_standard_mla_tiled_params(
    q4_kv_b: bool,
    use_subgroup: bool,
) -> Result<flm_ops::shader::mla_prefill_absorbed::Params> {
    let qk_head_dim = MLA_QK_NOPE_DIM.saturating_add(MLA_QK_ROPE_DIM);
    let latent_cache_dim = MLA_KV_LORA_RANK.saturating_add(MLA_QK_ROPE_DIM);
    Ok(flm_ops::shader::mla_prefill_absorbed::Params::builder()
        .scalar(flm_ops::shader::mla_prefill_absorbed::Scalar::F32)
        .workgroup_size(MLA_WORKGROUP_SIZE)
        .kv_lora_rank(std_u32(MLA_KV_LORA_RANK)?)
        .latent_cache_dim(std_u32(latent_cache_dim)?)
        .num_heads(std_u32(MLA_NUM_HEADS)?)
        .qk_head_dim(std_u32(qk_head_dim)?)
        .qk_nope_dim(std_u32(MLA_QK_NOPE_DIM)?)
        .qk_rope_dim(std_u32(MLA_QK_ROPE_DIM)?)
        .v_head_dim(std_u32(MLA_V_HEAD_DIM)?)
        .q4_kv_b(q4_kv_b)
        .subgroup(use_subgroup)
        .tile_q(MLA_PREFILL_TILE_Q)
        .build())
}

/// Fetches or compiles the cached `TILE_Q = 4` dense MLA prefill bundle for `device`.
pub(super) fn get_or_compile_mla_tiled_dense_kernels(
    device: &Arc<dyn ComputeDevice>,
) -> Result<MlaTiledDenseKernels> {
    static CACHE: OnceLock<Mutex<Vec<CachedDenseEntry>>> = OnceLock::new();
    let mutex = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let mut guard = mutex
            .lock()
            .map_err(|e| Error::Compute(format!("{ERR_DENSE_CACHE_POISONED}: {e}")))?;
        guard.retain(|e| e.device.strong_count() > 0);
        if let Some(hit) = guard
            .iter()
            .find(|e| e.device.upgrade().is_some_and(|d| Arc::ptr_eq(&d, device)))
        {
            return Ok(hit.kernels.clone());
        }
    }

    let use_subgroup = device_supports_mla_subgroups(device.as_ref());
    let tpl = build_standard_mla_tiled_params(false, use_subgroup)?.template();
    let compile_entry = |id, ep: &'static str| -> Result<Arc<dyn ComputeKernel>> {
        let spec =
            flm_ops::embedded_spirv::resolve_kernel_spec(device.as_ref(), id, ep, Some(&tpl), None);
        device
            .compile(&spec)
            .map_err(|e| Error::Compute(format!("compile {ep} (TILE_Q={MLA_PREFILL_TILE_Q}): {e}")))
    };
    let compiled = MlaTiledDenseKernels {
        prefill_absorbed: compile_entry(ID_MLA_PREFILL_ABSORBED, MLA_PREFILL_ABSORBED_ENTRY)?,
        kv_b_proj: compile_entry(ID_KV_B_PROJ, MLA_KV_B_PROJ_ENTRY)?,
        prefill_expanded: compile_entry(ID_MLA_PREFILL_EXPANDED, MLA_PREFILL_EXPANDED_ENTRY)?,
    };

    let mut guard = mutex
        .lock()
        .map_err(|e| Error::Compute(format!("{ERR_DENSE_CACHE_POISONED}: {e}")))?;
    guard.retain(|e| e.device.strong_count() > 0);
    if let Some(hit) = guard
        .iter()
        .find(|e| e.device.upgrade().is_some_and(|d| Arc::ptr_eq(&d, device)))
    {
        return Ok(hit.kernels.clone());
    }
    guard.push(CachedDenseEntry {
        device: Arc::downgrade(device),
        kernels: compiled.clone(),
    });
    drop(guard);
    Ok(compiled)
}

/// Fetches or compiles the cached `TILE_Q = 4` compact Q4 absorbed MLA prefill kernel for `device`.
pub(super) fn get_or_compile_mla_tiled_q4_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedQ4Entry>>> = OnceLock::new();
    let mutex = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let mut guard = mutex
            .lock()
            .map_err(|e| Error::Compute(format!("{ERR_Q4_CACHE_POISONED}: {e}")))?;
        guard.retain(|e| e.device.strong_count() > 0);
        if let Some(hit) = guard
            .iter()
            .find(|e| e.device.upgrade().is_some_and(|d| Arc::ptr_eq(&d, device)))
        {
            return Ok(Arc::clone(&hit.kernel));
        }
    }

    let use_subgroup = device_supports_mla_subgroups(device.as_ref());
    let tpl = build_standard_mla_tiled_params(true, use_subgroup)?.template();
    let spec = flm_ops::embedded_spirv::resolve_kernel_spec(
        device.as_ref(),
        ID_MLA_PREFILL_ABSORBED_Q4,
        MLA_PREFILL_ABSORBED_Q4_ENTRY,
        Some(&tpl),
        None,
    );
    let compiled = device.compile(&spec).map_err(|e| {
        Error::Compute(format!(
            "compile {MLA_PREFILL_ABSORBED_Q4_ENTRY} (TILE_Q={MLA_PREFILL_TILE_Q}): {e}"
        ))
    })?;

    let mut guard = mutex
        .lock()
        .map_err(|e| Error::Compute(format!("{ERR_Q4_CACHE_POISONED}: {e}")))?;
    guard.retain(|e| e.device.strong_count() > 0);
    if let Some(hit) = guard
        .iter()
        .find(|e| e.device.upgrade().is_some_and(|d| Arc::ptr_eq(&d, device)))
    {
        return Ok(Arc::clone(&hit.kernel));
    }
    guard.push(CachedQ4Entry {
        device: Arc::downgrade(device),
        kernel: Arc::clone(&compiled),
    });
    drop(guard);
    Ok(compiled)
}

/// Pre-compiles both dense (`absorbed`, `kv_b_proj`, `expanded`) and compact Q4 (`absorbed_q4`)
/// `TILE_Q = 4` batched MLA prefill kernels on `device` so prompts crossing the `T >= 170`
/// expanded-MLA crossover incur zero lazy shader compiles.
pub(crate) fn prewarm_mla_tiled_kernels(device: &Arc<dyn ComputeDevice>) -> bool {
    let dense_ok = match get_or_compile_mla_tiled_dense_kernels(device) {
        Ok(_bundle) => true,
        Err(err) => {
            tracing::debug!(error = %err, "MLA tiled dense prefill prewarm skipped");
            false
        }
    };
    let q4_ok = match get_or_compile_mla_tiled_q4_kernel(device) {
        Ok(_kernel) => true,
        Err(err) => {
            tracing::debug!(error = %err, "MLA tiled Q4 prefill prewarm skipped");
            false
        }
    };
    dense_ok || q4_ok
}
