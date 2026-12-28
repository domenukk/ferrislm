//! Fused single-token KDA decode step over the concatenated input projection buffer.
//!
//! One dispatch runs `short_conv1d_decode + kda_norm_qk + kda_gating + 8-warp/16-cluster coalesced
//! recurrent delta rule + rmsnorm_gated` over either the full `[q; k; v; f; g; b]` layout or
//! the compact Qwen `[q; k; v; g; f(per-head); b]` layout.

use std::sync::{Arc, LazyLock};

use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId, KernelSpec, PerDevice,
};

use super::{KdaAttention, record::KdaRecordBindings};
use crate::{
    constants::KDA_L2_NORM_EPS,
    modules::{
        ComputeResultExt,
        device_kernel_cache::{CachedKernel, get_or_compile_per_device},
    },
};

const ENV_FLM_DIAG_NO_QWEN_FUSED: &str = "FLM_DIAG_NO_QWEN_FUSED";
const ENV_BOOL_FALSE_ZERO: &str = "0";
const ENV_BOOL_FALSE_WORD: &str = "false";

/// Parses an optional `FLM_DIAG_NO_QWEN_FUSED` value (`true` for non-empty values other than `"0"` or `"false"`).
#[must_use]
fn is_diag_no_qwen_fused_set(val: Option<&str>) -> bool {
    match val {
        Some(raw) => {
            let trimmed = raw.trim();
            !trimmed.is_empty()
                && trimmed != ENV_BOOL_FALSE_ZERO
                && !trimmed.eq_ignore_ascii_case(ENV_BOOL_FALSE_WORD)
        }
        None => false,
    }
}

fn read_diag_no_qwen_fused() -> bool {
    match std::env::var(ENV_FLM_DIAG_NO_QWEN_FUSED) {
        Ok(val) => is_diag_no_qwen_fused_set(Some(val.as_str())),
        Err(std::env::VarError::NotPresent) => is_diag_no_qwen_fused_set(None),
        Err(std::env::VarError::NotUnicode(raw)) => {
            tracing::warn!(
                env = ENV_FLM_DIAG_NO_QWEN_FUSED,
                ?raw,
                "non-UTF-8 diagnostic environment variable value; treating as enabled"
            );
            true
        }
    }
}

/// Diagnostic `FLM_DIAG_NO_QWEN_FUSED` switch read once per process (checked per KDA layer record).
static DIAG_NO_QWEN_FUSED: LazyLock<bool> = LazyLock::new(read_diag_no_qwen_fused);

/// Returns `true` when `FLM_DIAG_NO_QWEN_FUSED` disables the fused Qwen KDA decode kernel.
#[must_use]
pub(crate) fn is_diag_no_qwen_fused_active() -> bool {
    *DIAG_NO_QWEN_FUSED
}

const KDA_FUSED_DECODE_WG_SIZE: u32 = 256;
pub(super) const KDA_FUSED_DECODE_HEAD_DIM: usize = 128;
const KDA_FUSED_DECODE_HEAD_DIM_U32: u32 = 128;
const KDA_FUSED_DECODE_BINDINGS: u32 = 12;
const KDA_RECURRENT_8WARP_BINDINGS: u32 = 9;
const BYTES_PER_F32_U64: u64 = 4;
const COMPACT_PROJ_BLOCKS: usize = 4;
const COMPACT_HEAD_SCALARS: usize = 2;
const FULL_PROJ_BLOCKS: usize = 5;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct KdaDecodeFusedParams {
    num_heads: u32,
    scale: f32,
    qk_eps: f32,
    lower_bound: f32,
    o_norm_eps: f32,
    flags: u32,
    head_dim: u32,
}

const FLAG_USE_RMS_NORM: u32 = 1 << 0;
const FLAG_USE_SOFTPLUS: u32 = 1 << 1;
const FLAG_USE_SILU: u32 = 1 << 2;
const FLAG_COMPACT_F: u32 = 1 << 3;
/// Forces the 16-lane subgroup-cluster recurrent delta rule even on 32-wide desktop GPUs.
pub(super) const FLAG_FORCE_SG16: u32 = 1 << 4;
/// Bit in `KdaRecurrentRmsnormGatedParams::use_silu` that forces the 16-lane cluster path.
pub(super) const RECURRENT_FORCE_SG16_BIT: u32 = 1 << 1;

const ID_KDA_RECURRENT_8WARP_F32: KernelId = KernelId::new("kda_recurrent_8warp_f32");
const ID_KDA_DECODE_FUSED_F32: KernelId = KernelId::new("kda_decode_fused_f32");
const LABEL_KDA_RECURRENT_8WARP_F32: &str = "kda_recurrent_8warp_f32";
const LABEL_KDA_DECODE_FUSED_F32: &str = "kda_decode_fused_f32";

#[cfg(test)]
const TEST_HEAD_DIM_F32: f32 = 128.0;
#[cfg(test)]
const TEST_SCALE_EXP: f32 = -0.5;
#[cfg(test)]
const TEST_LOWER_BOUND: f32 = -5.0;
#[cfg(test)]
const TEST_O_NORM_EPS: f32 = 1.0e-6;

fn compile_kda_decode_fused_variant(
    device: &dyn ComputeDevice,
    id: KernelId,
    fused_prologue: bool,
    label: &str,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    let tpl = flm_ops::shader::kda_decode_fused::Params::builder()
        .scalar(flm_ops::shader::kda_decode_fused::Scalar::F32)
        .workgroup_size(KDA_FUSED_DECODE_WG_SIZE)
        .fused_prologue(fused_prologue)
        .build()
        .template();
    let entry_point: &'static str = flm_ops::shader::kda_decode_fused::ENTRY_POINT.into();
    let spec = if device.supports_spirv()
        && let Some(spv) = flm_ops::embedded_spirv::lookup_embedded_for_template(
            flm_ops::shader::kda_decode_fused::NAME,
            entry_point,
            &tpl,
        ) {
        KernelSpec::from_spirv(id, spv.words(), spv.bindings(), spv.workgroup_size())
            .with_entry_point(entry_point)
            .with_push_constant_size(spv.push_constant_size())
    } else {
        KernelSpec::new(id, "")
            .with_entry_point(entry_point)
            .with_template(&tpl)
    };
    device
        .compile(&spec)
        .map_err(|e| flm_common::Error::Compute(format!("compile {label}: {e}")))
}

fn metal_kda_tg_threads(device: &dyn ComputeDevice) -> u32 {
    if device.caps().max_workgroup_invocations
        >= flm_ops::metal_decode::METAL_KDA_DEFAULT_TG_THREADS
    {
        flm_ops::metal_decode::METAL_KDA_DEFAULT_TG_THREADS
    } else {
        KDA_FUSED_DECODE_WG_SIZE
    }
}

/// Pre-compiles the fused single-token KDA decode and 8-warp recurrent kernels on `device` when supported.
pub fn prewarm_kda_decode_fused_kernel(device: &Arc<dyn ComputeDevice>) {
    let caps = device.caps();
    if caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && caps.max_workgroup_invocations >= KDA_FUSED_DECODE_WG_SIZE
        && device
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_none()
    {
        if flm_ops::metal_decode::supports_metal_decode_msl(device.as_ref()) {
            let tg_threads = metal_kda_tg_threads(device.as_ref());
            if caps.max_bindings_per_dispatch >= KDA_FUSED_DECODE_BINDINGS
                && let Err(err) = flm_ops::metal_decode::get_or_compile_metal_kda_decode_kernel(
                    device,
                    flm_ops::metal_decode::MetalKdaDecodePlan {
                        tg_threads,
                        fused_prologue: true,
                    },
                )
            {
                tracing::warn!(error = %err, "failed to prewarm Metal MSL kda_decode_fused kernel");
            }
            if caps.max_bindings_per_dispatch >= KDA_RECURRENT_8WARP_BINDINGS
                && let Err(err) = flm_ops::metal_decode::get_or_compile_metal_kda_decode_kernel(
                    device,
                    flm_ops::metal_decode::MetalKdaDecodePlan {
                        tg_threads,
                        fused_prologue: false,
                    },
                )
            {
                tracing::warn!(error = %err, "failed to prewarm Metal MSL kda_recurrent kernel");
            }
        }
        if caps.max_bindings_per_dispatch >= KDA_FUSED_DECODE_BINDINGS
            && let Err(err) = get_or_compile_kda_decode_fused_kernel(device)
        {
            tracing::warn!(
                error = %err,
                "failed to prewarm kda_decode_fused_f32 kernel"
            );
        }
        if caps.max_bindings_per_dispatch >= KDA_RECURRENT_8WARP_BINDINGS
            && let Err(err) = get_or_compile_kda_recurrent_8warp_kernel(device)
        {
            tracing::warn!(
                error = %err,
                "failed to prewarm kda_recurrent_8warp_f32 kernel"
            );
        }
    }
}

fn get_or_compile_kda_recurrent_8warp_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    static CACHE: PerDevice<CachedKernel> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || {
        compile_kda_decode_fused_variant(
            device.as_ref(),
            ID_KDA_RECURRENT_8WARP_F32,
            false,
            LABEL_KDA_RECURRENT_8WARP_F32,
        )
    })
}

/// Records the `256`-lane (`8`-warp or `16`-cluster) `kda_recurrent_rmsnorm_gated` `f32` fast path
/// when `head_dim == 128` and subgroup arithmetic is supported.
pub(super) fn try_record_recurrent_8warp_step(
    cmd: &mut CommandStream,
    qmv_kernel: &dyn ComputeKernel,
    operands: &[&dyn Binding; 9],
    params: &flm_ops::kernels::kda::KdaRecurrentRmsnormGatedParams,
) -> flm_common::Result<bool> {
    let is_cpu = qmv_kernel.as_any().is::<flm_ops::device::cpu::CpuKernel>();
    let caps = cmd.device().caps();
    let f32_norm_bytes = u64::from(params.head_dim).saturating_mul(BYTES_PER_F32_U64);
    let f32_out_bytes = u64::from(params.num_heads)
        .saturating_mul(u64::from(params.head_dim))
        .saturating_mul(BYTES_PER_F32_U64);
    let [_, _, _, _, _, _, norm_w, _, out_y] = *operands;
    if is_cpu
        || params.head_dim != KDA_FUSED_DECODE_HEAD_DIM_U32
        || norm_w.size_bytes() != f32_norm_bytes
        || out_y.size_bytes() < f32_out_bytes
        || !caps.subgroup.supports_basic
        || !caps.subgroup.supports_arithmetic
        || caps.max_workgroup_invocations < KDA_FUSED_DECODE_WG_SIZE
        || caps.max_bindings_per_dispatch < KDA_RECURRENT_8WARP_BINDINGS
    {
        return Ok(false);
    }
    let mut push_params = *params;
    let force_sg16 = crate::modules::qmv_fast_sg16::force_sg16_rows()
        || (push_params.use_silu & RECURRENT_FORCE_SG16_BIT) != 0;
    if force_sg16 {
        push_params.use_silu |= RECURRENT_FORCE_SG16_BIT;
    }
    let kernel =
        if !force_sg16 && flm_ops::metal_decode::supports_metal_decode_msl(cmd.device().as_ref()) {
            flm_ops::metal_decode::get_or_compile_metal_kda_decode_kernel(
                cmd.device(),
                flm_ops::metal_decode::MetalKdaDecodePlan {
                    tg_threads: metal_kda_tg_threads(cmd.device().as_ref()),
                    fused_prologue: false,
                },
            )?
        } else {
            get_or_compile_kda_recurrent_8warp_kernel(cmd.device())?
        };
    cmd.dispatch_with(
        kernel.as_ref(),
        Dispatch::linear(push_params.num_heads),
        operands,
        bytemuck::bytes_of(&push_params),
    )
    .compute()?;
    cmd.barrier_compute().compute()?;
    Ok(true)
}

fn get_or_compile_kda_decode_fused_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    static CACHE: PerDevice<CachedKernel> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || {
        compile_kda_decode_fused_variant(
            device.as_ref(),
            ID_KDA_DECODE_FUSED_F32,
            true,
            LABEL_KDA_DECODE_FUSED_F32,
        )
    })
}

impl KdaAttention {
    /// Records the fused single-token KDA decode step (`prologue + recurrent + rmsnorm_gated`)
    /// directly over `in_proj_out` when `head_dim == 128` and `f32` subgroup execution is active.
    pub(super) fn try_record_fused_decode_step(
        &self,
        cmd: &mut CommandStream,
        qmv_kernel: &dyn ComputeKernel,
        in_proj_out: &dyn Binding,
        bindings: &KdaRecordBindings<'_>,
    ) -> flm_common::Result<bool> {
        let extra_flags = if crate::modules::qmv_fast_sg16::force_sg16_rows() {
            FLAG_FORCE_SG16
        } else {
            0
        };
        self.try_record_fused_decode_step_with_extra_flags(
            cmd,
            qmv_kernel,
            in_proj_out,
            bindings,
            extra_flags,
        )
    }

    pub(super) fn try_record_fused_decode_step_with_extra_flags(
        &self,
        cmd: &mut CommandStream,
        qmv_kernel: &dyn ComputeKernel,
        in_proj_out: &dyn Binding,
        bindings: &KdaRecordBindings<'_>,
        extra_flags: u32,
    ) -> flm_common::Result<bool> {
        let is_cpu = qmv_kernel.as_any().is::<flm_ops::device::cpu::CpuKernel>();
        let caps = cmd.device().caps();
        if is_cpu
            || (self.is_qwen && *DIAG_NO_QWEN_FUSED)
            || self.head_dim != KDA_FUSED_DECODE_HEAD_DIM
            || self.proj_dim != self.num_heads.saturating_mul(KDA_FUSED_DECODE_HEAD_DIM)
            || !caps.subgroup.supports_basic
            || !caps.subgroup.supports_arithmetic
            || caps.max_workgroup_invocations < KDA_FUSED_DECODE_WG_SIZE
            || caps.max_bindings_per_dispatch < KDA_FUSED_DECODE_BINDINGS
        {
            return Ok(false);
        }
        let elems_to_bytes = |elems: usize| -> flm_common::Result<u64> {
            u64::try_from(elems.saturating_mul(size_of::<f32>())).map_err(|err| {
                flm_common::Error::Config(format!("KDA fused decode byte size overflow: {err}"))
            })
        };
        // Compact Qwen layout: `[q; k; v; g; f(per-head); b]`; full layout: `[q; k; v; f; g; b]`.
        let compact_bytes = elems_to_bytes(
            self.proj_dim
                .saturating_mul(COMPACT_PROJ_BLOCKS)
                .saturating_add(self.num_heads.saturating_mul(COMPACT_HEAD_SCALARS)),
        )?;
        let full_bytes = elems_to_bytes(
            self.proj_dim
                .saturating_mul(FULL_PROJ_BLOCKS)
                .saturating_add(self.num_heads),
        )?;
        let proj_bytes = elems_to_bytes(self.proj_dim)?;
        let in_bytes = in_proj_out.size_bytes();
        let compact_f = self.is_qwen && in_bytes == compact_bytes;
        if (!compact_f && in_bytes < full_bytes) || bindings.gate.dt_bias.size_bytes() < proj_bytes
        {
            return Ok(false);
        }
        let num_heads_u32 = u32::try_from(self.num_heads)
            .map_err(|e| flm_common::Error::Config(format!("KDA num_heads overflow: {e}")))?;
        let mut flags = extra_flags;
        if self.is_qwen {
            flags |= FLAG_USE_RMS_NORM | FLAG_USE_SOFTPLUS;
            if !self.use_sigmoid_gate {
                flags |= FLAG_USE_SILU;
            }
        }
        if compact_f {
            flags |= FLAG_COMPACT_F;
        }
        let params = KdaDecodeFusedParams {
            num_heads: num_heads_u32,
            scale: self.scale,
            qk_eps: KDA_L2_NORM_EPS,
            lower_bound: self.lower_bound,
            o_norm_eps: self.o_norm.eps,
            flags,
            head_dim: KDA_FUSED_DECODE_HEAD_DIM_U32,
        };
        let kernel = if (flags & FLAG_FORCE_SG16) == 0
            && flm_ops::metal_decode::supports_metal_decode_msl(cmd.device().as_ref())
        {
            flm_ops::metal_decode::get_or_compile_metal_kda_decode_kernel(
                cmd.device(),
                flm_ops::metal_decode::MetalKdaDecodePlan {
                    tg_threads: metal_kda_tg_threads(cmd.device().as_ref()),
                    fused_prologue: true,
                },
            )?
        } else {
            get_or_compile_kda_decode_fused_kernel(cmd.device())?
        };
        cmd.dispatch_with(
            kernel.as_ref(),
            Dispatch::linear(num_heads_u32),
            &[
                in_proj_out,
                bindings.conv.q.weight,
                bindings.conv.q.state,
                bindings.conv.k.weight,
                bindings.conv.k.state,
                bindings.conv.v.weight,
                bindings.conv.v.state,
                bindings.gate.a_log,
                bindings.gate.dt_bias,
                bindings.ssm.state,
                bindings.out_norm.weight,
                bindings.out_norm.out,
            ],
            bytemuck::bytes_of(&params),
        )
        .compute()?;
        cmd.barrier_compute().compute()?;
        Ok(true)
    }
}

#[cfg(test)]
fn record_kda_decode_fused_for_test(
    cmd: &mut CommandStream,
    num_heads: u32,
    is_qwen_compact: bool,
    force_sg16: bool,
    operands: &[&dyn Binding; 12],
) -> flm_common::Result<()> {
    let mut flags = if is_qwen_compact {
        FLAG_USE_RMS_NORM | FLAG_USE_SOFTPLUS | FLAG_USE_SILU | FLAG_COMPACT_F
    } else {
        0
    };
    if force_sg16 {
        flags |= FLAG_FORCE_SG16;
    }
    let params = KdaDecodeFusedParams {
        num_heads,
        scale: TEST_HEAD_DIM_F32.powf(TEST_SCALE_EXP),
        qk_eps: KDA_L2_NORM_EPS,
        lower_bound: TEST_LOWER_BOUND,
        o_norm_eps: TEST_O_NORM_EPS,
        flags,
        head_dim: KDA_FUSED_DECODE_HEAD_DIM_U32,
    };
    let kernel = get_or_compile_kda_decode_fused_kernel(cmd.device())?;
    cmd.dispatch_with(
        kernel.as_ref(),
        Dispatch::linear(num_heads),
        operands,
        bytemuck::bytes_of(&params),
    )
    .compute()?;
    cmd.barrier_compute().compute()
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::sync::Arc;

    use flm_ops::kernels::kda::KDA_HEAD_DIM;
    use gpu_compute::{CommandStream, ComputeDevice, TypedBuffer};

    use super::{is_diag_no_qwen_fused_set, record_kda_decode_fused_for_test};
    use crate::modules::ComputeResultExt;

    const ERR_DIM_OVERFLOW: &str = "KDA fused decode test dimension overflow";
    const TEST_NUM_HEADS: usize = 4;
    const TEST_NUM_HEADS_U32: u32 = 4;
    const TEST_STEPS: usize = 4;
    const SG16_PARITY_TOL: f32 = 1.0e-6;

    #[test]
    fn test_is_diag_no_qwen_fused_set_parses_values() {
        assert!(!is_diag_no_qwen_fused_set(None));
        assert!(!is_diag_no_qwen_fused_set(Some("")));
        assert!(!is_diag_no_qwen_fused_set(Some("   ")));
        assert!(!is_diag_no_qwen_fused_set(Some("0")));
        assert!(!is_diag_no_qwen_fused_set(Some(" 0 ")));
        assert!(!is_diag_no_qwen_fused_set(Some("false")));
        assert!(!is_diag_no_qwen_fused_set(Some("FALSE")));
        assert!(is_diag_no_qwen_fused_set(Some("1")));
        assert!(is_diag_no_qwen_fused_set(Some("true")));
        assert!(is_diag_no_qwen_fused_set(Some("enabled")));
    }

    fn usize_to_u16(value: usize) -> flm_common::Result<u16> {
        u16::try_from(value)
            .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_DIM_OVERFLOW}: {e}")))
    }

    fn seeded_vec(len: usize, seed: usize, scale: f32) -> flm_common::Result<Vec<f32>> {
        let mut out = Vec::with_capacity(len);
        for idx in 0..len {
            let rem = usize_to_u16((idx * 13 + seed) % 251)?;
            out.push(((f32::from(rem) / 125.5) - 1.0) * scale);
        }
        Ok(out)
    }

    fn max_abs_err(lhs: &[f32], rhs: &[f32]) -> f32 {
        lhs.iter()
            .zip(rhs.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn test_kda_decode_fused_sg16_vs_default_parity() -> flm_common::Result<()> {
        let ctx = match gpu_compute::vulkan::context::Context::new() {
            Ok(ctx) => ctx,
            Err(err) => {
                flm_testkit::gpu::skip_without_vulkan(&err.to_string());
                return Ok(());
            }
        };
        let device: Arc<dyn ComputeDevice> = Arc::new(ctx);
        let proj_dim = TEST_NUM_HEADS * KDA_HEAD_DIM;
        let state_len = TEST_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM;

        for is_qwen_compact in [false, true] {
            let in_len = if is_qwen_compact {
                proj_dim * 4 + TEST_NUM_HEADS * 2
            } else {
                proj_dim * 5 + TEST_NUM_HEADS
            };
            let q_w = TypedBuffer::<f32>::storage_from(
                device.as_ref(),
                &seeded_vec(proj_dim * 4, 3, 0.3)?,
            )
            .compute()?;
            let k_w = TypedBuffer::<f32>::storage_from(
                device.as_ref(),
                &seeded_vec(proj_dim * 4, 7, 0.3)?,
            )
            .compute()?;
            let v_w = TypedBuffer::<f32>::storage_from(
                device.as_ref(),
                &seeded_vec(proj_dim * 4, 11, 0.3)?,
            )
            .compute()?;
            let a_log = TypedBuffer::<f32>::storage_from(
                device.as_ref(),
                &seeded_vec(TEST_NUM_HEADS, 17, 0.4)?,
            )
            .compute()?;
            let dt_bias =
                TypedBuffer::<f32>::storage_from(device.as_ref(), &seeded_vec(proj_dim, 23, 0.2)?)
                    .compute()?;
            let mut norm_w_vec = Vec::with_capacity(KDA_HEAD_DIM);
            for idx in 0..KDA_HEAD_DIM {
                norm_w_vec.push(0.85 + 0.3 * (f32::from(usize_to_u16(idx)?) / 128.0));
            }
            let norm_w =
                TypedBuffer::<f32>::storage_from(device.as_ref(), &norm_w_vec).compute()?;

            let init_conv = seeded_vec(proj_dim * 3, 29, 0.15)?;
            let init_state = seeded_vec(state_len, 31, 0.05)?;

            let qs_ref = TypedBuffer::<f32>::storage_from(device.as_ref(), &init_conv).compute()?;
            let ks_ref = TypedBuffer::<f32>::storage_from(device.as_ref(), &init_conv).compute()?;
            let vs_ref = TypedBuffer::<f32>::storage_from(device.as_ref(), &init_conv).compute()?;
            let st_ref =
                TypedBuffer::<f32>::storage_from(device.as_ref(), &init_state).compute()?;
            let out_ref = TypedBuffer::<f32>::storage(device.as_ref(), proj_dim).compute()?;

            let qs_sg16 =
                TypedBuffer::<f32>::storage_from(device.as_ref(), &init_conv).compute()?;
            let ks_sg16 =
                TypedBuffer::<f32>::storage_from(device.as_ref(), &init_conv).compute()?;
            let vs_sg16 =
                TypedBuffer::<f32>::storage_from(device.as_ref(), &init_conv).compute()?;
            let st_sg16 =
                TypedBuffer::<f32>::storage_from(device.as_ref(), &init_state).compute()?;
            let out_sg16 = TypedBuffer::<f32>::storage(device.as_ref(), proj_dim).compute()?;

            for step in 0..TEST_STEPS {
                let inp = TypedBuffer::<f32>::storage_from(
                    device.as_ref(),
                    &seeded_vec(in_len, 41 + step * 19, 0.4)?,
                )
                .compute()?;
                let mut cmd = CommandStream::recording(Arc::clone(&device)).compute()?;
                record_kda_decode_fused_for_test(
                    &mut cmd,
                    TEST_NUM_HEADS_U32,
                    is_qwen_compact,
                    false,
                    &[
                        &inp, &q_w, &qs_ref, &k_w, &ks_ref, &v_w, &vs_ref, &a_log, &dt_bias,
                        &st_ref, &norm_w, &out_ref,
                    ],
                )?;
                record_kda_decode_fused_for_test(
                    &mut cmd,
                    TEST_NUM_HEADS_U32,
                    is_qwen_compact,
                    true,
                    &[
                        &inp, &q_w, &qs_sg16, &k_w, &ks_sg16, &v_w, &vs_sg16, &a_log, &dt_bias,
                        &st_sg16, &norm_w, &out_sg16,
                    ],
                )?;
                cmd.submit_and_wait().compute()?;

                let max_y_err =
                    max_abs_err(&out_ref.read().compute()?, &out_sg16.read().compute()?);
                assert!(
                    max_y_err < SG16_PARITY_TOL,
                    "compact={is_qwen_compact} step={step} fused sg16 out_y max_err {max_y_err:.3e}"
                );
            }

            let max_s_err = max_abs_err(&st_ref.read().compute()?, &st_sg16.read().compute()?);
            assert!(
                max_s_err < SG16_PARITY_TOL,
                "compact={is_qwen_compact} fused sg16 state_s max_err {max_s_err:.3e}"
            );
        }
        Ok(())
    }
}
