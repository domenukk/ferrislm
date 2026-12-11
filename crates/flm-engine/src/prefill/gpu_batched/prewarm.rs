//! Batched prefill GPU pipeline prewarming and initial `GpuPrefillScratch` allocation.

use std::sync::Arc;

use flm_model::model::Model;
use gpu_compute::ComputeDevice;

use super::GpuPrefillScratch;

const PREWARM_TILE_M_U32: u32 = 8;
const PREWARM_SCRATCH_ROWS: usize = 64;

fn log_prewarm_ok<T, E: std::fmt::Display>(stage: &str, res: Result<T, E>) -> bool {
    if let Err(err) = res {
        tracing::debug!(stage, error = %err, "Batched prefill prewarm skipped");
        return false;
    }
    true
}

/// Pre-compile both `32x32` and `64x64` tiled Apple Metal `simdgroup_matrix` prefill pipelines
/// (`packed_sb = true`) so the first cold `M >= 64` prompt incurs zero lazy Metal compilation.
pub(crate) fn prewarm_metal_simdgroup_tiled_kernels(ctx: &Arc<dyn ComputeDevice>) {
    if !flm_ops::metal_simdgroup::MetalSimdgroupGemmProvider::is_hardware_supported(ctx.as_ref()) {
        return;
    }
    let caps = ctx.caps();
    for (stage, m, n) in [
        ("metal_simdgroup_tiled_32x32", 32usize, 64usize),
        ("metal_simdgroup_tiled_64x64", 64usize, 64usize),
    ] {
        let plan = flm_ops::metal_simdgroup::select_metal_simdgroup_tiled_plan(caps, m, n, true);
        log_prewarm_ok(
            stage,
            flm_ops::metal_simdgroup::get_or_compile_metal_simdgroup_tiled_kernel(ctx, plan),
        );
    }
}

fn prewarm_metal_decode_kernels(ctx: &Arc<dyn ComputeDevice>, model: &Model, has_moe: bool) {
    use flm_ops::metal_decode::{
        MetalF32GemvKind, MetalMlaKvBLoraKind, MetalMoeQmvKind, MetalQmvKind, MetalQmvShape,
        get_or_compile_metal_f32_gemv_kernel, get_or_compile_metal_mla_kv_b_lora_kernel,
        get_or_compile_metal_moe_qmv_kernel, get_or_compile_metal_qmv_kernel,
        supports_metal_decode_msl,
    };
    if !supports_metal_decode_msl(ctx.as_ref()) {
        return;
    }
    for shape in [
        MetalQmvShape::Narrow,
        MetalQmvShape::MidWide,
        MetalQmvShape::VocabWide,
    ] {
        log_prewarm_ok(
            "metal_qmv",
            get_or_compile_metal_qmv_kernel(ctx, MetalQmvKind::Qmv { shape }),
        );
        log_prewarm_ok(
            "metal_rmsnorm_qmv",
            get_or_compile_metal_qmv_kernel(ctx, MetalQmvKind::RmsnormQmv { shape }),
        );
    }
    for mid_wide in [false, true] {
        log_prewarm_ok(
            "metal_swiglu_down",
            get_or_compile_metal_qmv_kernel(
                ctx,
                MetalQmvKind::SwigluDown {
                    mid_wide,
                    use_geglu: false,
                    clamp_swiglu: false,
                },
            ),
        );
    }
    let has_any_lora = model.layers.iter().any(|l| {
        let attn_lora = match &l.attention {
            flm_model::model::AttentionModule::Kda(kda) => kda.has_active_lora(),
            flm_model::model::AttentionModule::Mla(mla) => mla.has_active_lora(),
            flm_model::model::AttentionModule::Gqa(gqa) => gqa.has_active_lora(),
            flm_model::model::AttentionModule::Mamba2(_)
            | flm_model::model::AttentionModule::Rwkv7(_) => false,
        };
        let mlp_lora = match &l.mlp {
            flm_model::MlpModule::Dense(d) => d.has_active_lora(),
            flm_model::MlpModule::Moe(m) => m.has_active_lora(),
        };
        attn_lora || mlp_lora
    });
    if has_any_lora {
        for shape in [MetalQmvShape::Narrow, MetalQmvShape::MidWide] {
            log_prewarm_ok(
                "metal_qmv_lora",
                get_or_compile_metal_qmv_kernel(ctx, MetalQmvKind::QmvLora { shape }),
            );
        }
        log_prewarm_ok(
            "metal_f32_gemv_lora_down",
            get_or_compile_metal_f32_gemv_kernel(ctx, MetalF32GemvKind::LoraDownBatch),
        );
    }
    let has_mla_kv_b_lora = model.layers.iter().any(|l| {
        matches!(
            &l.attention,
            flm_model::model::AttentionModule::Mla(mla) if mla.kv_b_lora.is_some()
        )
    });
    if has_mla_kv_b_lora {
        for kind in [MetalMlaKvBLoraKind::AbsorbQ, MetalMlaKvBLoraKind::ValueOut] {
            log_prewarm_ok(
                "metal_mla_kv_b_lora",
                get_or_compile_metal_mla_kv_b_lora_kernel(ctx, kind),
            );
        }
    }
    if has_moe {
        log_prewarm_ok(
            "metal_f32_gemv_router",
            get_or_compile_metal_f32_gemv_kernel(ctx, MetalF32GemvKind::MoeRouterLogits),
        );
        log_prewarm_ok(
            "metal_moe_gather_qmv",
            get_or_compile_metal_moe_qmv_kernel(ctx, MetalMoeQmvKind::GatherQmv),
        );
        log_prewarm_ok(
            "metal_moe_swiglu_down",
            get_or_compile_metal_moe_qmv_kernel(
                ctx,
                MetalMoeQmvKind::SwigluDown {
                    clamp_swiglu: false,
                },
            ),
        );
    }
}

/// Pre-compile multi-token (`M >= 2`) batched prefill pipelines and pre-allocate a compact
/// `64`-row [`GpuPrefillScratch`] on non-streaming GPU models so timed prefill incurs zero lazy
/// shader compilations or scratch allocations after a single-token warm-up.
pub(crate) fn prewarm_batched_prefill_pipelines_and_scratch(
    ctx: &Arc<dyn ComputeDevice>,
    model: &Model,
    kernels: &flm_ops::KernelRegistry,
) -> Option<GpuPrefillScratch> {
    if cfg!(target_arch = "wasm32")
        || ctx.is_lost()
        || ctx.as_any().downcast_ref::<flm_ops::CpuDevice>().is_some()
        || ctx.caps().max_workgroup_invocations
            < gpu_compute::caps::MIN_COMPUTE_INVOCATIONS_PER_WORKGROUP
    {
        return None;
    }
    let gs_u32 = match u32::try_from(model.lm_head.group_size) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(
                group_size = model.lm_head.group_size,
                error = %err,
                "Skipping batched prefill prewarm: lm_head.group_size overflows u32"
            );
            return None;
        }
    };
    let has_moe = model
        .layers
        .iter()
        .any(|l| matches!(l.mlp, flm_model::MlpModule::Moe(_)));
    prewarm_metal_simdgroup_tiled_kernels(ctx);
    prewarm_metal_decode_kernels(ctx, model, has_moe);
    for (stage, res) in [
        ("gemm_4bit_tiled", kernels.gemm_4bit_tiled_pinned(ctx)),
        (
            "gemm_4bit_tiled_m16",
            kernels.gemm_4bit_tiled_m16_pinned(ctx),
        ),
        (
            "gemm_4bit_tiled_m24",
            kernels.gemm_4bit_tiled_m24_pinned(ctx),
        ),
        (
            "gemm_4bit_tiled_m48",
            kernels.gemm_4bit_tiled_m48_pinned(ctx),
        ),
        (
            "kv_cache_write_f32",
            flm_ops::kernels::kv_precision::get_or_compile_kv_cache_write_f32_kernel(ctx),
        ),
        (
            "qmm_small_m_packed",
            kernels.qmm_small_m_packed_variant(PREWARM_TILE_M_U32, gs_u32),
        ),
    ] {
        log_prewarm_ok(stage, res);
    }
    if has_moe {
        log_prewarm_ok(
            "gather_qmm_small_m_packed",
            kernels.gather_qmm_small_m_packed_variant(PREWARM_TILE_M_U32, gs_u32),
        );
    }
    if ctx.caps().has_integer_dot_product {
        log_prewarm_ok("mmq_4bit_packed", kernels.mmq_4bit_packed_kernel().cloned());
        log_prewarm_ok(
            "quantize_q8_1",
            kernels.try_get_lazy_pipeline(flm_ops::kernels::q8_1::ID_QUANTIZE_Q8_1),
        );
    }
    crate::prefill::batched_gemm::prewarm_split_kernels(ctx);
    flm_model::modules::gqa::GqaAttention::prewarm_qkv_prep_f32(ctx);
    flm_model::modules::kda::prewarm_kda_decode_fused_kernel(ctx);
    flm_model::modules::dense_down_fused::prewarm_dense_down_inplace_kernel(ctx);
    let slot_pool_kernel = if has_moe {
        crate::prefill::gpu_batched_mlp::prewarm_moe_csr_kernels(ctx, gs_u32);
        match crate::prefill::gpu_batched_mlp::compile_gather_qmm_small_m_slot_pool_packed_kernel(
            ctx,
            PREWARM_TILE_M_U32,
            gs_u32,
        ) {
            Ok(kernel) => Some(kernel),
            Err(err) => {
                tracing::debug!(error = %err, "Prewarming gather_qmm_small_m_slot_pool_kernel skipped");
                None
            }
        }
    } else {
        None
    };

    let mut warmed_gqa = false;
    let mut warmed_kda = false;
    let mut warmed_mla = false;
    for layer in model.layers.iter().filter(|l| l.is_active()) {
        match &layer.attention {
            flm_model::model::AttentionModule::Gqa(gqa) if !warmed_gqa => {
                warmed_gqa = log_prewarm_ok("gqa_batch", gqa.prewarm_batch(ctx, kernels));
            }
            flm_model::model::AttentionModule::Kda(kda)
                if !warmed_kda && flm_ops::kernels::kda::kda_chunk_rows_supports(kda.head_dim) =>
            {
                warmed_kda = log_prewarm_ok(
                    "kda_chunk_rows",
                    flm_ops::kernels::kda::get_or_compile_kda_chunk_rows_kernel(ctx, kernels.dtype),
                );
            }
            flm_model::model::AttentionModule::Mla(mla)
                if !warmed_mla && mla.is_standard_dims() =>
            {
                warmed_mla = crate::prefill::gpu_batched_mla::prewarm_mla_tiled_kernels(ctx);
            }
            _ => {}
        }
        if warmed_gqa && warmed_kda && warmed_mla {
            break;
        }
    }

    if model.expert_store.is_none() && Arc::ptr_eq(&model.context, ctx) {
        match GpuPrefillScratch::new(model, PREWARM_SCRATCH_ROWS) {
            Ok(mut scratch) => {
                scratch.gather_qmm_small_m_slot_pool_kernel = slot_pool_kernel;
                return Some(scratch);
            }
            Err(err) => {
                tracing::debug!(error = %err, "Prewarm GpuPrefillScratch allocation skipped");
            }
        }
    }
    None
}
