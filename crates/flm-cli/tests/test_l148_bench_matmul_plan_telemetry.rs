// verification-level: V8
//! `L148.D.1` Gate R for `docs/design/llama_cpp_parity.md` §2.2 / §8.5 row `A.1`:
//! `flm bench` must report the [`flm_ops::registry::MatmulPlan`] the engine actually selected.
//!
//! The reported plan is compared against [`flm_ops::registry::MatmulPlan::resolve`] evaluated in
//! this test on device capabilities probed from an independently created Vulkan (Lavapipe)
//! context. Forcing `MatmulPlan::HandTiledWgsl` in the engine's plan selection
//! (`KernelRegistry::matmul_plan`, `crates/flm-ops/src/registry.rs`) changes the telemetry field
//! and this test must notice.
#![cfg(test)]

use flm_cli::{
    backend::BackendKind,
    cmd::bench::{
        BenchOptions, CoopmatTier, MatmulPlanKind, Measured, MeasuredMatmulPlan,
        run_bench_with_options,
    },
};
use flm_common::WeightScheme;
use flm_ops::registry::{COOPMAT_MIN_M, MatmulPlan};

/// Fixture quantization group size (`TinyBailingSpec::default().quant`).
const FIXTURE_QUANT_GROUP: usize = 64;
/// Fixture vocabulary; large enough to embed every byte-level token the tiny tokenizer emits.
const FIXTURE_VOCAB_SIZE: usize = flm_testkit::tiny_tokenizer::TINY_MODEL_VOCAB_SIZE;
/// Fixture depth: one dense layer plus one `MoE` layer.
const FIXTURE_NUM_LAYERS: usize = 2;
/// Fixture intermediate width.
const FIXTURE_INTERMEDIATE: usize = 128;
/// Timed decode tokens.
const DECODE_TOKENS: usize = 2;
/// Byte-level prompt whose token count reaches [`COOPMAT_MIN_M`] so the large-`M` tier is
/// exercised by a single prefill chunk (the smallest chunk policy is `PREFILL_CHUNK_CLASS_S_MIN = 16`).
const PROMPT_16_BYTES: &str = "sixteen bytes!!!";
/// Decode always resolves at `M = 1`.
const DECODE_M_TOKENS: usize = 1;

fn setup_tiny_bench_dir() -> tempfile::TempDir {
    let temp_dir = tempfile::Builder::new()
        .prefix("flm_test_l148_matmul_plan_telemetry")
        .tempdir()
        .expect("create tempdir");
    let spec = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: FIXTURE_VOCAB_SIZE,
        num_layers: FIXTURE_NUM_LAYERS,
        intermediate_size: FIXTURE_INTERMEDIATE,
        ..Default::default()
    };
    spec.create_in_dir(temp_dir.path())
        .expect("create tiny model");
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(temp_dir.path(), spec.vocab_size)
        .expect("write tiny tokenizer");
    temp_dir
}

fn expect_measured(field: &str, value: &Measured<MeasuredMatmulPlan>) -> MeasuredMatmulPlan {
    match value {
        Measured::Value(plan) => *plan,
        other => panic!("{field} must be measured on the Vulkan path, got {other:?}"),
    }
}

#[test]
fn test_coopmat_plan_reported_in_bench_telemetry() {
    let Ok(probe_ctx) = gpu_compute::vulkan::Context::new() else {
        assert!(
            !flm_testkit::gpu::require_gpu_env(),
            "Vulkan context creation failed while {} is set",
            flm_testkit::gpu::ENV_REQUIRE_GPU
        );
        flm_testkit::gpu::warn_no_gpu();
        return;
    };
    let caps = probe_ctx.caps().clone();
    let scheme = WeightScheme::Affine4 {
        group: FIXTURE_QUANT_GROUP,
    };

    let tmp = setup_tiny_bench_dir();
    let tokenizer =
        flm_tokenizer::load_tokenizer_from_dir(tmp.path()).expect("load tiny tokenizer");
    let prompt_tokens = tokenizer
        .encode(PROMPT_16_BYTES, true)
        .expect("encode prompt")
        .len();
    assert_eq!(
        prompt_tokens, COOPMAT_MIN_M,
        "fixture precondition: the byte-level prompt must tokenize to exactly COOPMAT_MIN_M tokens"
    );

    flm_engine::prefill::reset_batched_dense_blocks_total();
    let report = run_bench_with_options(&BenchOptions {
        model_dir: tmp.path(),
        arch: None,
        tokens: DECODE_TOKENS,
        warmup_tokens: 0,
        profile_tokens: 1,
        drop_page_cache: false,
        prompt: Some(PROMPT_16_BYTES),
        json_output: true,
        baseline_path: None,
        output_markdown: None,
        generate_baseline: None,
        community_json: None,
        backend: BackendKind::Vulkan,
        no_prerouter: true,
        slots: None,
        cold_cache: false,
        stream_mode: None,
        prefill_ondemand: false,
    })
    .expect("run bench on Lavapipe");

    // 1. Prefill: the engine's recorded plan equals the independently resolved plan for the
    //    prompt length on the probed caps.
    let prefill = expect_measured("matmul_plan.prefill", &report.matmul_plan.prefill);
    assert_eq!(
        prefill.m_tokens, prompt_tokens,
        "prefill chunk M must equal the prompt token count (single chunk)"
    );
    // `L148.E.1`: the pure resolver names the `VK_NV_cooperative_matrix2` tier when the ICD
    // advertises it, but `KernelRegistry::matmul_plan` serves the KHR tier until a provider
    // registers `KERNEL_ID_QMM_COOPMAT2_DIRECT`; mirror that gate here.
    let expected_prefill = match MatmulPlan::resolve(prompt_tokens, scheme, &caps) {
        MatmulPlan::CoopMat2Direct => MatmulPlan::CoopMat16,
        plan @ (MatmulPlan::Mmv
        | MatmulPlan::SmallMMmq
        | MatmulPlan::IntegerMmq
        | MatmulPlan::CoopMat16
        | MatmulPlan::SimdgroupMatrix8
        | MatmulPlan::HandTiledWgsl) => plan,
    };
    assert_eq!(
        prefill.plan, expected_prefill,
        "reported prefill plan {} != MatmulPlan::resolve({prompt_tokens}, {scheme:?}, caps) = {expected_prefill:?}",
        prefill.plan
    );
    assert_ne!(
        expected_prefill,
        MatmulPlan::Mmv,
        "oracle sanity: M = {prompt_tokens} must not resolve to the single-token tier"
    );

    // 2. Decode: single-token decode must report the `M = 1` tier.
    let decode = expect_measured("matmul_plan.decode", &report.matmul_plan.decode);
    assert_eq!(decode.m_tokens, DECODE_M_TOKENS);
    let expected_decode = MatmulPlan::resolve(DECODE_M_TOKENS, scheme, &caps);
    assert_eq!(decode.plan, expected_decode);
    assert_eq!(decode.plan, MatmulPlanKind::Mmv);

    // 3. CoopMat tier mirrors the probed capability bit.
    let expected_tier = if caps.supports_cooperative_matrix2 {
        CoopmatTier::Nv2
    } else if caps.supports_cooperative_matrix {
        CoopmatTier::Khr
    } else {
        CoopmatTier::Unsupported
    };
    assert_eq!(
        report.matmul_plan.coopmat_tier,
        Measured::Value(expected_tier)
    );

    // 4. The quantize_q8_1 count is a measured value on the Vulkan path (its magnitude depends on
    //    the plan: `IntegerMmq` quantizes activations once per matmul, other tiers never).
    let Measured::Value(q8_1_dispatches) = report.matmul_plan.q8_1_quantize_dispatches else {
        panic!(
            "q8_1_quantize_dispatches must be measured on the Vulkan path, got {:?}",
            report.matmul_plan.q8_1_quantize_dispatches
        );
    };
    if expected_prefill == MatmulPlan::IntegerMmq {
        assert!(
            q8_1_dispatches > 0 || flm_engine::prefill::batched_dense_blocks_total() > 0,
            "IntegerMmq prefill must record at least one quantize_q8_1 dispatch or batched dense GEMM block"
        );
    }

    // 5. JSON round-trip preserves the typed telemetry.
    let json = serde_json::to_string(&report).expect("serialize report");
    let decoded: flm_cli::cmd::bench::BenchmarkReport =
        serde_json::from_str(&json).expect("deserialize report");
    assert_eq!(decoded.matmul_plan, report.matmul_plan);
}
