// verification-level: V5
//! V5 real-GPU integration tests for `L184.E.2`: per-device kernel cache migration onto
//! [`gpu_compute::PerDevice`] across `crates/flm-model/src/modules/`.
//!
//! Verifies on physical Vulkan (`AMD Radeon PRO W6400`) and Mesa Lavapipe:
//! 1. Cache-hit reuse: repeat lookups hit `PerDevice` directly with `0` pipeline compiles,
//!    `0` `Context::kernel_cache_misses`, `0` `Context::kernel_cache_hits`, and identical
//!    `Arc::ptr_eq` kernel handles.
//! 2. Multi-device isolation: two independent Vulkan [`Context`] instances compile and cache
//!    distinct pipelines (`!Arc::ptr_eq`) without cross-device leakage.
//! 3. Clean device drop: dropping a `ComputeDevice` immediately releases both the device
//!    (`Weak<dyn ComputeDevice>::strong_count() == 0`) and its weakly-cached `VkPipeline` /
//!    `VkDevice` handles (`Weak<dyn ComputeKernel>::strong_count() == 0`), and a freshly created
//!    replacement device compiles cleanly without stale entries or pointer-reuse ABA hazards.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::sync::Arc;

use flm_common::{DType, spec::RopeStyle};
use flm_model::{
    constants::{NIBBLES_PER_U32, QUANT_GROUP_SIZE},
    modules::{
        GqaAttention, GqaConfig, GqaProjections, Mamba2SsdState, ProjBindings, QuantLinear,
        QuantProjBindings, Rwkv7State,
        argmax_fast::prewarm_argmax_fast_kernels,
        dense_down_fused::prewarm_dense_down_inplace_kernel,
        get_or_compile_moe_combine_residual_kernel, get_or_compile_moe_row_cluster_kernels,
        gqa::{
            GqaCacheBindings, GqaKvCache, GqaNormBindings, GqaProjBindings, GqaRecordBindings,
            GqaRecordKernels, GqaRecordParams, GqaScratchBindings, cache::KvPrecision,
            record::SPLITK_DECODE_SEQ_THRESHOLD,
        },
        kda::prewarm_kda_decode_fused_kernel,
        qmv_fast::{FastQmvOp, prewarm_qmv_fast_kernels, resolve_fast_qmv_kernel},
        vision::{
            VisionArchitecture, VisionEncoder, VisionPatchMerger, VisionPatchProjector,
            VisionTransformerBlock,
        },
    },
};
use flm_ops::registry::KernelRegistry;
use flm_testkit::gpu::{DEVICE_NAME_VULKAN, require_gpu_env, warn_gpu_skip};
use gpu_compute::{CommandStream, ComputeDevice, ComputeKernel, vulkan::Context};
use half::bf16;

const FAST_QMV_REG_IN: u32 = 512;
const FAST_QMV_DIRECT_IN: u32 = 2048;

const GQA_NUM_HEADS: usize = 4;
const GQA_NUM_KV_HEADS: usize = 2;
const GQA_HEAD_DIM: usize = 64;
const GQA_HIDDEN: usize = GQA_NUM_HEADS * GQA_HEAD_DIM;
const GQA_KV_DIM: usize = GQA_NUM_KV_HEADS * GQA_HEAD_DIM;
const GQA_MAX_SEQ_LEN: usize = SPLITK_DECODE_SEQ_THRESHOLD + 8;
const GQA_SPLITK_POS: usize = SPLITK_DECODE_SEQ_THRESHOLD;
const GQA_SPLITK_SEQ_LEN: usize = SPLITK_DECODE_SEQ_THRESHOLD + 1;
const GQA_ROPE_THETA: f64 = 10_000.0;
const GQA_PARTIAL_ROTARY: f64 = 1.0;

const RECURRENT_HEADS: usize = 4;
const RECURRENT_HEAD_DIM: usize = 16;
const RECURRENT_D_STATE: usize = 8;

const VIT_PATCH_SIZE: usize = 8;
const VIT_RGB_CHANNELS: usize = 3;
const VIT_GRID_SIDE: usize = 4;
const VIT_D_MODEL: usize = 32;
const VIT_D_FF: usize = 64;
const VIT_NUM_HEADS: usize = 4;
const VIT_WINDOW_SIZE: usize = 2;
const VIT_MERGE_SIZE: usize = 2;
const VIT_MERGED_FACTOR: usize = VIT_MERGE_SIZE * VIT_MERGE_SIZE;
const VIT_LLM_HIDDEN: usize = 64;

const SEED_WEIGHT_SCALE: f32 = 0.025;
const SEED_INPUT_SCALE: f32 = 0.15;
const PHASE_A: f32 = 0.13;
const PHASE_B: f32 = 0.19;
const PHASE_C: f32 = 0.29;
const PHASE_D: f32 = 0.37;

const SUBGROUP_SIZE_SG16: u32 = 16;
const SUBGROUP_SIZE_SG32: u32 = 32;
const FAST_QMV_MIN_WG: u32 = 128;
const FAST_QMV_MIN_BINDINGS: u32 = 6;

#[derive(Clone, Copy, Debug)]
struct ContextCacheStats {
    compiles: usize,
    misses: usize,
    hits: usize,
}

impl ContextCacheStats {
    fn snapshot(ctx: &Context) -> Self {
        Self {
            compiles: ctx.compile_count(),
            misses: ctx.kernel_cache_misses(),
            hits: ctx.kernel_cache_hits(),
        }
    }

    fn assert_no_reprobe_since(self, before: Self, label: &str) {
        assert_eq!(
            self.compiles, before.compiles,
            "{label}: expected 0 new device compiles on PerDevice cache hit"
        );
        assert_eq!(
            self.misses, before.misses,
            "{label}: expected 0 Context::kernel_cache misses on PerDevice cache hit"
        );
        assert_eq!(
            self.hits, before.hits,
            "{label}: expected 0 Context::kernel_cache hits (PerDevice must short-circuit before device.compile)"
        );
    }
}

fn as_device(ctx: &Arc<Context>) -> Arc<dyn ComputeDevice> {
    let cloned: Arc<Context> = Arc::clone(ctx);
    cloned
}

fn acquire_vulkan_context() -> Option<Arc<Context>> {
    match Context::new() {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(err) => {
            assert!(
                !require_gpu_env(),
                "Vulkan compute context required by FLM_REQUIRE_GPU=1 but unavailable: {err}"
            );
            warn_gpu_skip(DEVICE_NAME_VULKAN, &err.to_string());
            None
        }
    }
}

fn seeded_vec(len: usize, phase: f32, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let idx = f32::from(u16::try_from(i % 4093).expect("index fits u16"));
            (idx * phase + 0.5).sin() * scale
        })
        .collect()
}

fn make_quant_linear(in_features: usize, out_features: usize) -> QuantLinear {
    let words_per_row = in_features.div_ceil(NIBBLES_PER_U32);
    let groups_per_row = in_features.div_ceil(QUANT_GROUP_SIZE);
    QuantLinear::new(
        in_features,
        out_features,
        QUANT_GROUP_SIZE,
        vec![0x8888_8888_u32; out_features * words_per_row],
        vec![bf16::from_f32(0.015_625); out_features * groups_per_row],
        vec![bf16::from_f32(-0.125); out_features * groups_per_row],
    )
}

fn device_supports_fast_qmv(dev: &Arc<dyn ComputeDevice>) -> bool {
    let caps = dev.caps();
    caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && caps.max_bindings_per_dispatch >= FAST_QMV_MIN_BINDINGS
        && caps.max_workgroup_invocations >= FAST_QMV_MIN_WG
        && matches!(
            caps.subgroup.subgroup_size,
            SUBGROUP_SIZE_SG16 | SUBGROUP_SIZE_SG32
        )
}

fn collect_public_fast_kernels(dev: &Arc<dyn ComputeDevice>) -> Vec<Arc<dyn ComputeKernel>> {
    let mut kernels = Vec::new();
    kernels.push(
        get_or_compile_moe_combine_residual_kernel(dev, DType::F32)
            .expect("compile moe_combine_residual f32"),
    );
    if dev.caps().supports_f16 {
        kernels.push(
            get_or_compile_moe_combine_residual_kernel(dev, DType::F16)
                .expect("compile moe_combine_residual f16"),
        );
    }
    if device_supports_fast_qmv(dev) {
        let moe_mr =
            get_or_compile_moe_row_cluster_kernels(dev).expect("compile moe_row_cluster kernels");
        kernels.push(moe_mr.gather_qmv);
        kernels.push(moe_mr.swiglu_down_proj);
        for op in [FastQmvOp::Qmv, FastQmvOp::QmvLora, FastQmvOp::RmsnormQmv] {
            kernels.push(
                resolve_fast_qmv_kernel(dev, op, FAST_QMV_REG_IN)
                    .expect("resolve reg1024 fast QMV kernel"),
            );
            kernels.push(
                resolve_fast_qmv_kernel(dev, op, FAST_QMV_DIRECT_IN)
                    .expect("resolve direct fast QMV kernel"),
            );
        }
    }
    kernels
}

fn prewarm_all_module_caches(dev: &Arc<dyn ComputeDevice>) {
    GqaAttention::prewarm_qkv_prep_f32(dev);
    prewarm_kda_decode_fused_kernel(dev);
    prewarm_argmax_fast_kernels(dev);
    prewarm_dense_down_inplace_kernel(dev);
    prewarm_qmv_fast_kernels(dev);
}

#[test]
fn test_direct_kernel_caches_reuse_isolate_and_release_vkdevice_on_drop() {
    let Some(ctx1) = acquire_vulkan_context() else {
        return;
    };
    let dev1 = as_device(&ctx1);
    let ctx2 = Context::new().expect("second Vulkan Context::new must succeed");
    let ctx2 = Arc::new(ctx2);
    let dev2 = as_device(&ctx2);

    let before_cold_1 = ContextCacheStats::snapshot(&ctx1);
    let k1_first = collect_public_fast_kernels(&dev1);
    let after_cold_1 = ContextCacheStats::snapshot(&ctx1);
    assert!(
        after_cold_1.misses > before_cold_1.misses,
        "cold compile on dev1 must compile at least one kernel"
    );

    let k1_second = collect_public_fast_kernels(&dev1);
    let after_warm_1 = ContextCacheStats::snapshot(&ctx1);
    after_warm_1.assert_no_reprobe_since(after_cold_1, "direct fast kernels warm dev1");
    assert_eq!(k1_first.len(), k1_second.len());
    for (idx, (a, b)) in k1_first.iter().zip(k1_second.iter()).enumerate() {
        assert!(
            Arc::ptr_eq(a, b),
            "kernel #{idx} on dev1 must return identical Arc on repeat PerDevice lookup"
        );
    }

    let before_cold_2 = ContextCacheStats::snapshot(&ctx2);
    let k2_first = collect_public_fast_kernels(&dev2);
    let after_cold_2 = ContextCacheStats::snapshot(&ctx2);
    assert!(
        after_cold_2.misses > before_cold_2.misses,
        "dev2 must compile its own pipelines independently of dev1"
    );
    for (idx, (a, b)) in k1_first.iter().zip(k2_first.iter()).enumerate() {
        assert!(
            !Arc::ptr_eq(a, b),
            "kernel #{idx} must be isolated between dev1 and dev2"
        );
    }
    let k2_second = collect_public_fast_kernels(&dev2);
    let after_warm_2 = ContextCacheStats::snapshot(&ctx2);
    after_warm_2.assert_no_reprobe_since(after_cold_2, "direct fast kernels warm dev2");
    for (a, b) in k2_first.iter().zip(k2_second.iter()) {
        assert!(Arc::ptr_eq(a, b));
    }

    // Drop dev1 and verify BOTH the ComputeDevice AND every weakly-cached VkPipeline drop immediately.
    let weak_dev1 = Arc::downgrade(&dev1);
    let weak_k1s: Vec<_> = k1_first.iter().map(Arc::downgrade).collect();
    drop(k1_first);
    drop(k1_second);
    drop(ctx1);
    drop(dev1);

    assert_eq!(
        weak_dev1.strong_count(),
        0,
        "PerDevice caches must not keep dropped ComputeDevice alive"
    );
    for (idx, weak_k) in weak_k1s.iter().enumerate() {
        assert_eq!(
            weak_k.strong_count(),
            0,
            "weakly-cached GPU kernel #{idx} must drop immediately when its ComputeDevice drops"
        );
    }

    // Create a replacement device after dropping dev1 and verify clean compile + hit reuse.
    let ctx3 = Arc::new(Context::new().expect("replacement Vulkan Context::new must succeed"));
    let dev3 = as_device(&ctx3);
    let before_cold_3 = ContextCacheStats::snapshot(&ctx3);
    let k3_first = collect_public_fast_kernels(&dev3);
    let after_cold_3 = ContextCacheStats::snapshot(&ctx3);
    assert!(
        after_cold_3.misses > before_cold_3.misses,
        "replacement dev3 must compile fresh pipelines after dev1 drop"
    );
    let k3_second = collect_public_fast_kernels(&dev3);
    let after_warm_3 = ContextCacheStats::snapshot(&ctx3);
    after_warm_3.assert_no_reprobe_since(after_cold_3, "direct fast kernels warm dev3");
    for (a, b) in k3_first.iter().zip(k3_second.iter()) {
        assert!(Arc::ptr_eq(a, b));
    }
}

#[test]
fn test_prewarm_module_caches_zero_reprobe_and_clean_device_drop() {
    let Some(ctx1) = acquire_vulkan_context() else {
        return;
    };
    let dev1 = as_device(&ctx1);

    let before_cold = ContextCacheStats::snapshot(&ctx1);
    prewarm_all_module_caches(&dev1);
    let after_cold = ContextCacheStats::snapshot(&ctx1);
    assert!(
        after_cold.misses > before_cold.misses,
        "initial prewarm across gqa/kda/argmax/dense_down/qmv_fast must compile pipelines"
    );

    prewarm_all_module_caches(&dev1);
    let after_warm = ContextCacheStats::snapshot(&ctx1);
    after_warm.assert_no_reprobe_since(after_cold, "prewarm_all_module_caches repeat dev1");

    // Second live device compiles independently and also hits PerDevice cleanly on repeat.
    let ctx2 = Arc::new(Context::new().expect("second Vulkan Context::new must succeed"));
    let dev2 = as_device(&ctx2);
    let before_cold_2 = ContextCacheStats::snapshot(&ctx2);
    prewarm_all_module_caches(&dev2);
    let after_cold_2 = ContextCacheStats::snapshot(&ctx2);
    assert!(
        after_cold_2.misses > before_cold_2.misses,
        "prewarm on independent dev2 must compile pipelines"
    );
    prewarm_all_module_caches(&dev2);
    let after_warm_2 = ContextCacheStats::snapshot(&ctx2);
    after_warm_2.assert_no_reprobe_since(after_cold_2, "prewarm_all_module_caches repeat dev2");

    // Drop dev1 and ensure no strong device reference leaks in any prewarm cache.
    let weak_dev1 = Arc::downgrade(&dev1);
    drop(ctx1);
    drop(dev1);
    assert_eq!(
        weak_dev1.strong_count(),
        0,
        "prewarm PerDevice caches must not pin dropped ComputeDevice"
    );

    // Repeat on dev2 to confirm pruning dev1's stale slots preserves dev2's warm entries.
    prewarm_all_module_caches(&dev2);
    let after_prune_2 = ContextCacheStats::snapshot(&ctx2);
    after_prune_2.assert_no_reprobe_since(after_warm_2, "dev2 warm hit after dev1 drop");
}

fn build_test_gqa() -> GqaAttention {
    GqaAttention::new(
        GqaConfig {
            num_heads: GQA_NUM_HEADS,
            num_kv_heads: GQA_NUM_KV_HEADS,
            head_dim: GQA_HEAD_DIM,
            softcap: 0.0,
            sliding_window: 0,
            rope_theta: GQA_ROPE_THETA,
            rope_style: RopeStyle::Neox,
            attn_output_gate: false,
            partial_rotary_factor: GQA_PARTIAL_ROTARY,
        },
        GqaProjections {
            q_proj: make_quant_linear(GQA_HIDDEN, GQA_HIDDEN),
            k_proj: make_quant_linear(GQA_HIDDEN, GQA_KV_DIM),
            v_proj: make_quant_linear(GQA_HIDDEN, GQA_KV_DIM),
            o_proj: make_quant_linear(GQA_HIDDEN, GQA_HIDDEN),
            q_norm: None,
            k_norm: None,
        },
    )
}

fn run_gqa_rope_pack_and_splitk_step(
    ctx: &Arc<Context>,
    dev: &Arc<dyn ComputeDevice>,
    registry: &KernelRegistry,
    gqa: &GqaAttention,
) {
    let kernels = GqaRecordKernels::from_registry(registry, RopeStyle::Neox);
    let in_x = ctx.storage::<f32>(GQA_HIDDEN).expect("alloc in_x");
    let out_y = ctx.storage::<f32>(GQA_HIDDEN).expect("alloc out_y");
    let q_buf = ctx.storage::<f32>(GQA_HIDDEN).expect("alloc q_buf");
    let k_buf = ctx.storage::<f32>(GQA_KV_DIM).expect("alloc k_buf");
    let v_buf = ctx.storage::<f32>(GQA_KV_DIM).expect("alloc v_buf");
    let attn_out = ctx.storage::<f32>(GQA_HIDDEN).expect("alloc attn_out");

    let q_wq = ctx
        .storage::<u32>(GQA_HIDDEN * GQA_HIDDEN.div_ceil(NIBBLES_PER_U32))
        .expect("alloc q_wq");
    let q_s = ctx
        .storage::<f32>(GQA_HIDDEN * GQA_HIDDEN.div_ceil(QUANT_GROUP_SIZE))
        .expect("alloc q_s");
    let q_b = ctx
        .storage::<f32>(GQA_HIDDEN * GQA_HIDDEN.div_ceil(QUANT_GROUP_SIZE))
        .expect("alloc q_b");

    let kv_wq = ctx
        .storage::<u32>(GQA_KV_DIM * GQA_HIDDEN.div_ceil(NIBBLES_PER_U32))
        .expect("alloc kv_wq");
    let kv_s = ctx
        .storage::<f32>(GQA_KV_DIM * GQA_HIDDEN.div_ceil(QUANT_GROUP_SIZE))
        .expect("alloc kv_s");
    let kv_b = ctx
        .storage::<f32>(GQA_KV_DIM * GQA_HIDDEN.div_ceil(QUANT_GROUP_SIZE))
        .expect("alloc kv_b");

    let mut kv_cache =
        GqaKvCache::with_precision(GQA_NUM_KV_HEADS, GQA_HEAD_DIM, KvPrecision::Fp8E4m3);
    kv_cache
        .allocate_device(ctx.as_ref(), GQA_MAX_SEQ_LEN)
        .expect("allocate Fp8E4m3 KV cache");
    let kv_full = kv_cache.device_buffer().expect("kv_cache device buffer");
    let words_per_tensor = kv_cache.words_for_tokens(GQA_MAX_SEQ_LEN);
    let k_slice = kv_full
        .try_slice(0..words_per_tensor)
        .expect("k_slice must succeed");
    let v_slice = kv_full
        .try_slice(words_per_tensor..words_per_tensor * 2)
        .expect("v_slice must succeed");

    let bindings = GqaRecordBindings {
        in_x: &in_x,
        out_y: &out_y,
        proj: GqaProjBindings {
            q: ProjBindings::base(QuantProjBindings::separate_f32(&q_wq, &q_s, &q_b)),
            k: ProjBindings::base(QuantProjBindings::separate_f32(&kv_wq, &kv_s, &kv_b)),
            v: ProjBindings::base(QuantProjBindings::separate_f32(&kv_wq, &kv_s, &kv_b)),
            o: ProjBindings::base(QuantProjBindings::separate_f32(&q_wq, &q_s, &q_b)),
        },
        scratch: GqaScratchBindings {
            q: &q_buf,
            k: &k_buf,
            v: &v_buf,
            attn_out: &attn_out,
        },
        cache: GqaCacheBindings {
            kv_cache: kv_full,
            k_slice: &k_slice,
            v_slice: &v_slice,
        },
        norm: GqaNormBindings::default(),
        lora_scratch: None,
    };

    let mut cmd = CommandStream::recording(Arc::clone(dev)).expect("start CommandStream");
    gqa.record_decode(
        &mut cmd,
        &kernels,
        &bindings,
        GqaRecordParams {
            pos: GQA_SPLITK_POS,
            seq_len: GQA_SPLITK_SEQ_LEN,
            max_seq_len: GQA_MAX_SEQ_LEN,
            cache_precision: None,
        },
    )
    .expect("record GQA Fp8E4m3 split-K decode");
    assert_eq!(
        cmd.dispatch_count_for("gqa_decode_splitk_kernel"),
        1,
        "splitk_proxy_for must record 1 gqa_decode_splitk_kernel dispatch"
    );
    cmd.submit_and_wait().expect("submit GQA decode");
}

#[test]
fn test_gqa_pack_rope_table_and_splitk_proxy_reuse_and_no_cycle_leak() {
    let Some(ctx1) = acquire_vulkan_context() else {
        return;
    };
    let dev1 = as_device(&ctx1);
    let registry1 = KernelRegistry::new(Arc::clone(&dev1)).expect("compile KernelRegistry dev1");
    let gqa = build_test_gqa();

    // First GQA decode step compiles pack_kv_fp8 and table-driven RoPE kernel, and uses splitk_proxy_for.
    let before_cold = ContextCacheStats::snapshot(&ctx1);
    run_gqa_rope_pack_and_splitk_step(&ctx1, &dev1, &registry1, &gqa);
    let after_cold = ContextCacheStats::snapshot(&ctx1);
    assert!(
        after_cold.misses > before_cold.misses,
        "first GQA Fp8E4m3 decode must compile pack_kv_fp8 and table RoPE pipelines"
    );

    // Second step must hit PerDevice with 0 misses and 0 Context::kernel_cache hits.
    run_gqa_rope_pack_and_splitk_step(&ctx1, &dev1, &registry1, &gqa);
    let after_warm = ContextCacheStats::snapshot(&ctx1);
    after_warm.assert_no_reprobe_since(after_cold, "GQA pack + rope_table repeat dev1");

    // Verify dropping registry1 + dev1 immediately drops both device AND gqa_decode_fp8_e4m3 kernel
    // (regression proof that splitk_proxy_for no longer leaks a static reference cycle!).
    let weak_dev1 = Arc::downgrade(&dev1);
    let weak_fp8_decode = Arc::downgrade(&registry1.gqa_decode_fp8_e4m3);
    drop(registry1);
    drop(ctx1);
    drop(dev1);

    assert_eq!(
        weak_dev1.strong_count(),
        0,
        "GQA caches must not retain dropped ComputeDevice"
    );
    assert_eq!(
        weak_fp8_decode.strong_count(),
        0,
        "splitk_proxy_for must not retain a reference cycle pinning gqa_decode_fp8_e4m3"
    );
}

#[test]
fn test_recurrent_and_vit_per_device_caches_reuse_isolate_and_release() {
    let Some(ctx1) = acquire_vulkan_context() else {
        return;
    };
    let dev1 = as_device(&ctx1);
    let registry1 = KernelRegistry::new(Arc::clone(&dev1)).expect("compile KernelRegistry dev1");

    let dim = RECURRENT_HEADS * RECURRENT_HEAD_DIM;
    let x = seeded_vec(dim, PHASE_A, SEED_INPUT_SCALE);
    let mut out_mamba = vec![0.0_f32; dim];
    let mut out_rwkv = vec![0.0_f32; dim];
    let mut mamba = Mamba2SsdState::new(RECURRENT_HEADS, RECURRENT_HEAD_DIM, RECURRENT_D_STATE);
    let mut rwkv = Rwkv7State::new(RECURRENT_HEADS, RECURRENT_HEAD_DIM);

    let patch_dim = VIT_PATCH_SIZE * VIT_PATCH_SIZE * VIT_RGB_CHANNELS;
    let merged_dim = VIT_MERGED_FACTOR * VIT_D_MODEL;
    let stem = VisionPatchProjector::new(
        VIT_PATCH_SIZE,
        VIT_D_MODEL,
        seeded_vec(VIT_D_MODEL * patch_dim, PHASE_A, SEED_WEIGHT_SCALE),
        Some(seeded_vec(VIT_D_MODEL, PHASE_B, SEED_WEIGHT_SCALE)),
    )
    .expect("construct VisionPatchProjector");
    let vit_block = VisionTransformerBlock {
        d_vit: VIT_D_MODEL,
        num_heads: VIT_NUM_HEADS,
        window_size: VIT_WINDOW_SIZE,
        norm1_weight: vec![1.0_f32; VIT_D_MODEL],
        q_proj: seeded_vec(VIT_D_MODEL * VIT_D_MODEL, PHASE_A, SEED_WEIGHT_SCALE),
        k_proj: seeded_vec(VIT_D_MODEL * VIT_D_MODEL, PHASE_B, SEED_WEIGHT_SCALE),
        v_proj: seeded_vec(VIT_D_MODEL * VIT_D_MODEL, PHASE_C, SEED_WEIGHT_SCALE),
        o_proj: seeded_vec(VIT_D_MODEL * VIT_D_MODEL, PHASE_D, SEED_WEIGHT_SCALE),
        norm2_weight: vec![1.0_f32; VIT_D_MODEL],
        mlp_fc1: seeded_vec(VIT_D_FF * VIT_D_MODEL, PHASE_A, SEED_WEIGHT_SCALE),
        mlp_fc2: seeded_vec(VIT_D_MODEL * VIT_D_FF, PHASE_B, SEED_WEIGHT_SCALE),
        d_ff: VIT_D_FF,
    };
    let merger = VisionPatchMerger {
        d_vit: VIT_D_MODEL,
        d_llm: VIT_LLM_HIDDEN,
        merge_size: VIT_MERGE_SIZE,
        ln_q_weight: vec![1.0_f32; VIT_D_MODEL],
        mlp_fc1: seeded_vec(merged_dim * merged_dim, PHASE_C, SEED_WEIGHT_SCALE),
        mlp_fc2: seeded_vec(VIT_LLM_HIDDEN * merged_dim, PHASE_D, SEED_WEIGHT_SCALE),
    };
    let encoder = VisionEncoder {
        arch: VisionArchitecture::Qwen3Vl,
        patch_stem: stem,
        pos_embed: Some(seeded_vec(
            VIT_GRID_SIDE * VIT_GRID_SIDE * VIT_D_MODEL,
            PHASE_A,
            SEED_WEIGHT_SCALE,
        )),
        blocks: vec![vit_block],
        merger,
        deepstack_layer_indices: Vec::new(),
    };
    let img_side = VIT_GRID_SIDE * VIT_PATCH_SIZE;
    let rgb = seeded_vec(
        img_side * img_side * VIT_RGB_CHANNELS,
        PHASE_B,
        SEED_INPUT_SCALE,
    );

    // Cold pass on dev1 compiles recurrent (Mamba2 + RWKV7) and ViT (softmax + rope_2d + unshuffle_2d).
    let before_cold = ContextCacheStats::snapshot(&ctx1);
    mamba
        .step_token_gpu(&registry1, &x, &mut out_mamba)
        .expect("Mamba2 cold GPU step");
    rwkv.step_token_gpu(&registry1, &x, &mut out_rwkv)
        .expect("RWKV7 cold GPU step");
    let (vit_merged1, _, _, _) = encoder
        .forward_image_gpu(&registry1, &rgb, img_side, img_side)
        .expect("ViT cold GPU forward");
    let after_cold = ContextCacheStats::snapshot(&ctx1);
    assert!(
        after_cold.misses > before_cold.misses,
        "cold recurrent + ViT GPU execution must compile pipelines"
    );
    assert_ne!(vit_merged1.len(), 0);
    assert!(
        vit_merged1.iter().all(|v| v.is_finite()),
        "ViT cold dev1 output must be finite"
    );
    assert!(
        out_mamba.iter().all(|v| v.is_finite()),
        "Mamba2 cold dev1 output must be finite"
    );
    assert!(
        out_rwkv.iter().all(|v| v.is_finite()),
        "RWKV7 cold dev1 output must be finite"
    );

    // Warm pass on dev1 must hit PerDevice with 0 compiles, 0 misses, and 0 Context::kernel_cache hits.
    mamba
        .step_token_gpu(&registry1, &x, &mut out_mamba)
        .expect("Mamba2 warm GPU step");
    rwkv.step_token_gpu(&registry1, &x, &mut out_rwkv)
        .expect("RWKV7 warm GPU step");
    let (vit_merged2, _, _, _) = encoder
        .forward_image_gpu(&registry1, &rgb, img_side, img_side)
        .expect("ViT warm GPU forward");
    let after_warm = ContextCacheStats::snapshot(&ctx1);
    after_warm.assert_no_reprobe_since(after_cold, "recurrent + ViT warm dev1");
    assert_eq!(vit_merged1, vit_merged2);
    assert!(
        out_mamba.iter().all(|v| v.is_finite()),
        "Mamba2 warm dev1 output must be finite"
    );
    assert!(
        out_rwkv.iter().all(|v| v.is_finite()),
        "RWKV7 warm dev1 output must be finite"
    );

    // Independent dev2 compiles its own pipelines and hits PerDevice on warm pass.
    let ctx2 = Arc::new(Context::new().expect("second Vulkan Context::new must succeed"));
    let dev2 = as_device(&ctx2);
    let registry2 = KernelRegistry::new(Arc::clone(&dev2)).expect("compile KernelRegistry dev2");
    let mut mamba2 = Mamba2SsdState::new(RECURRENT_HEADS, RECURRENT_HEAD_DIM, RECURRENT_D_STATE);
    let mut rwkv2 = Rwkv7State::new(RECURRENT_HEADS, RECURRENT_HEAD_DIM);

    let before_cold_2 = ContextCacheStats::snapshot(&ctx2);
    mamba2
        .step_token_gpu(&registry2, &x, &mut out_mamba)
        .expect("Mamba2 cold dev2");
    rwkv2
        .step_token_gpu(&registry2, &x, &mut out_rwkv)
        .expect("RWKV7 cold dev2");
    let (vit_dev2_cold, _, _, _) = encoder
        .forward_image_gpu(&registry2, &rgb, img_side, img_side)
        .expect("ViT cold dev2");
    let after_cold_2 = ContextCacheStats::snapshot(&ctx2);
    assert!(
        after_cold_2.misses > before_cold_2.misses,
        "independent dev2 must compile recurrent + ViT pipelines"
    );
    assert!(
        out_mamba.iter().all(|v| v.is_finite()),
        "Mamba2 cold dev2 output must be finite"
    );
    assert!(
        out_rwkv.iter().all(|v| v.is_finite()),
        "RWKV7 cold dev2 output must be finite"
    );

    mamba2
        .step_token_gpu(&registry2, &x, &mut out_mamba)
        .expect("Mamba2 warm dev2");
    rwkv2
        .step_token_gpu(&registry2, &x, &mut out_rwkv)
        .expect("RWKV7 warm dev2");
    let (vit_dev2_warm, _, _, _) = encoder
        .forward_image_gpu(&registry2, &rgb, img_side, img_side)
        .expect("ViT warm dev2");
    let after_warm_2 = ContextCacheStats::snapshot(&ctx2);
    after_warm_2.assert_no_reprobe_since(after_cold_2, "recurrent + ViT warm dev2");
    assert_eq!(vit_dev2_cold, vit_dev2_warm);
    assert_eq!(vit_dev2_cold, vit_merged1);
    assert!(
        out_mamba.iter().all(|v| v.is_finite()),
        "Mamba2 warm dev2 output must be finite"
    );
    assert!(
        out_rwkv.iter().all(|v| v.is_finite()),
        "RWKV7 warm dev2 output must be finite"
    );

    // Drop dev1's state, registry, and device -> ComputeDevice must drop immediately.
    let weak_dev1 = Arc::downgrade(&dev1);
    drop(mamba);
    drop(rwkv);
    drop(registry1);
    drop(ctx1);
    drop(dev1);
    assert_eq!(
        weak_dev1.strong_count(),
        0,
        "recurrent and ViT PerDevice caches must release dropped ComputeDevice"
    );
}
