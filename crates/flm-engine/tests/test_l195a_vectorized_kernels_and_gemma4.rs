// verification-level: V5
#![forbid(unsafe_code)]
//! V5 dual-GPU (`AMD Radeon PRO W6400` + Mesa `Lavapipe` + `wgpu`) verification suite for `L195.A`:
//! vectorized `swiglu_down_packed` (`SwiGLU` + `GeGLU`), `qmv_packed` `if (accumulate)` guard,
//! `effective_known_subgroup_size` + vectorized `moe_mr16_core` across Vulkan & `wgpu`, 2-stage
//! `256`-WG `stochastic_sample`, and `Gemma-4` `in_token_id_buf` / `DecodeProfiler` / heap trim.

#![cfg(test)]

use std::sync::{Arc, OnceLock};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{
    AttentionKind, CfgIdx, ExpertBundleLayout, LayerIdx, LayerPlan, MlpKind, QuantScheme,
    RopeStyle, TokenId, WeightScheme,
};
use flm_engine::{
    SessionState, decode_step,
    sampling::{LogitSamplerPipeline, SamplingOptions, derive_step_seed},
};
use flm_model::{
    ModelConfig,
    loader::layers::try_repack_resident_quant_linear_4x8,
    model::{
        AttentionModule, DecodeProfiler, DecoderLayer, ForwardParams, Gemma4LayerExt,
        Gemma4ModelExt, Gemma4PerLayerInput, GraphWeights, KEY_ATTENTION, KEY_DENSE, MlpModule,
        Model, ScratchRegionPool, SlotPoolBinding,
        graph_weights::{DeviceQuantWeights, ExpertResidency, TensorRole, WeightRef},
        lookup_arena_in_token_id_buf, register_arena_in_token_id_buf,
    },
    modules::{
        DenseMlp, ExpertBundle, GqaAttention, GqaConfig, GqaProjections, MoeBlock, ProjBindings,
        QuantLinear, RmsNorm,
        dense_down_fused::resolve_swiglu_down_packed_kernel,
        dense_mlp::{
            DenseMlpKernels, DenseMlpProjBindings, DenseMlpRecordBindings, DenseMlpScratchBindings,
            MAX_FUSED_GEGLU_INTERMEDIATE_FEATURES,
        },
        linear::QmvRecordBindings,
        qmv_fast::effective_known_subgroup_size,
    },
};
use flm_ops::{
    kernels::{
        qgemm::{ID_GATHER_QMV_4BIT_MR16, ID_SWIGLU_DOWN_PROJ_MR16, QMV_ACCUMULATE_OUT_FLAG},
        sampling::{
            ID_SAMPLE_REDUCE, ID_STOCHASTIC_SAMPLE, ID_STOCHASTIC_SAMPLE_STAGE1,
            STOCHASTIC_STAGE1_WORKGROUPS, SampleReduceParams, StochasticSampleParams,
            stochastic_sample_cpu, try_record_stochastic_sample_two_stage,
        },
    },
    registry::{KernelRegistry, MatmulProjectionKind},
};
use flm_testkit::{TinyModelSpec, tolerance::rel_l2};
use gpu_compute::{
    CommandStream, ComputeDevice, DeviceCaps, DeviceKindHint, Dispatch, SubgroupSupport,
    TypedBuffer, caps::GpuArchitecture, wgpu::WgpuDevice,
};

const QUANT_GS: usize = 64;
const NIBBLES_PER_U32: usize = 8;
const PARITY_REL_L2_TOL: f64 = 1.5e-4;
const GEMMA4_F32_LOGIT_ABS_TOL: f32 = 5e-4;
const GEMMA4_Q8_MIN_COS_SIM: f64 = 0.9999;
const UNIT_SHIFT_BITS: u32 = 40;
const UNIT_SCALE_24: f32 = 16_777_216.0;
const DIST_DRAWS: u32 = 800;
const DIST_SIGMAS: f64 = 4.5;
const NAME_SWIGLU_DOWN_DENSE_INPLACE: &str = "swiglu_down_proj_dense_inplace";
const NAME_UNFUSED_SWIGLU: &str = "swiglu";

fn shared_gpu_device() -> Arc<dyn ComputeDevice> {
    static DEV: OnceLock<Arc<dyn ComputeDevice>> = OnceLock::new();
    Arc::clone(DEV.get_or_init(|| {
        Arc::new(
            gpu_compute::vulkan::Context::new()
                .expect("Vulkan ComputeDevice (W6400 or Lavapipe) must initialize"),
        )
    }))
}

fn shared_gpu_registry(dev: &Arc<dyn ComputeDevice>) -> Arc<KernelRegistry> {
    static REG: OnceLock<Arc<KernelRegistry>> = OnceLock::new();
    Arc::clone(REG.get_or_init(|| {
        Arc::new(
            KernelRegistry::new(Arc::clone(dev))
                .expect("KernelRegistry must compile on shared GPU device"),
        )
    }))
}

fn next_unit_f32(rng: &mut RomuDuoJrRand) -> f32 {
    let [b0, b1, b2, ..] = (rng.next() >> UNIT_SHIFT_BITS).to_le_bytes();
    let lo16 = u16::from_le_bytes([b0, b1]);
    f32::from(b2).mul_add(65_536.0, f32::from(lo16)) / UNIT_SCALE_24
}

fn seeded_f32_vec(seed: u64, len: usize, half_range: f32) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    std::iter::repeat_with(|| (2.0 * next_unit_f32(&mut rng) - 1.0) * half_range)
        .take(len)
        .collect()
}

fn make_seeded_quant_linear(in_f: usize, out_f: usize, seed: u64, boost: f32) -> QuantLinear {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let words_per_row = in_f.div_euclid(NIBBLES_PER_U32);
    let groups_per_row = in_f.div_euclid(QUANT_GS);
    let w_q: Vec<u32> = std::iter::repeat_with(|| {
        let [b0, b1, b2, b3, ..] = rng.next().to_le_bytes();
        u32::from_le_bytes([b0, b1, b2, b3])
    })
    .take(out_f * words_per_row)
    .collect();
    let in_u16 = u16::try_from(in_f.max(1)).expect("in_f fits u16");
    let base_scale = (boost / f32::from(in_u16).sqrt()).max(1e-4);
    let mut scales = Vec::with_capacity(out_f * groups_per_row);
    let mut biases = Vec::with_capacity(out_f * groups_per_row);
    for _ in 0..(out_f * groups_per_row) {
        let s = base_scale * (0.75 + 0.50 * next_unit_f32(&mut rng));
        let b_jitter = -7.5 + 0.5 * (2.0 * next_unit_f32(&mut rng) - 1.0);
        scales.push(half::bf16::from_f32(s));
        biases.push(half::bf16::from_f32(b_jitter * s));
    }
    QuantLinear::new(in_f, out_f, QUANT_GS, w_q, scales, biases)
}

fn make_seeded_rmsnorm(dim: usize, eps: f32, seed: u64) -> RmsNorm {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    RmsNorm::new(
        dim,
        eps,
        std::iter::repeat_with(|| 0.80 + 0.40 * next_unit_f32(&mut rng))
            .take(dim)
            .collect(),
    )
}

fn f64_gelu_tanh(x: f64) -> f64 {
    const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
    const COEFF: f64 = 0.044_715;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + COEFF * x * x * x)).tanh())
}

fn f64_silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn f64_qmv_row(lin: &QuantLinear, row: usize, x: &[f64]) -> f64 {
    let words_per_row = lin.in_features.div_euclid(NIBBLES_PER_U32);
    let groups_per_row = lin.in_features.div_euclid(lin.group_size);
    let words_per_group = lin.group_size.div_euclid(NIBBLES_PER_U32);
    let w_slice = lin.w_q.as_slice();
    let s_slice = lin.scales.as_slice();
    let b_slice = lin.biases.as_slice();
    let mut sum = 0.0_f64;
    for g in 0..groups_per_row {
        let scale = f64::from(s_slice[row * groups_per_row + g].to_f32());
        let bias = f64::from(b_slice[row * groups_per_row + g].to_f32());
        for w_in_g in 0..words_per_group {
            let w_idx = g * words_per_group + w_in_g;
            let word = w_slice[row * words_per_row + w_idx];
            for nib in 0..NIBBLES_PER_U32 {
                let q = f64::from((word >> (nib * 4)) & 0xF);
                let col = w_idx * NIBBLES_PER_U32 + nib;
                sum += (scale * q + bias) * x[col];
            }
        }
    }
    sum
}

fn f64_to_f32_rne(val: f64) -> f32 {
    if val == 0.0 {
        return 0.0;
    }
    let sign = if val.is_sign_negative() {
        -1.0_f32
    } else {
        1.0_f32
    };
    sign * flm_model::model::graph_weights::Gemma4Weights::rope_theta_f32(val.abs())
        .expect("finite f64 test reference fits f32")
}

fn f64_dense_mlp_reference(mlp: &DenseMlp, x: &[f32], residual: Option<&[f32]>) -> Vec<f32> {
    let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let mut act64 = Vec::with_capacity(mlp.intermediate_size);
    for i in 0..mlp.intermediate_size {
        let g = f64_qmv_row(&mlp.gate_proj, i, &x64);
        let u = f64_qmv_row(&mlp.up_proj, i, &x64);
        let activated = if mlp.use_geglu {
            f64_gelu_tanh(g) * u
        } else {
            f64_silu(g) * u
        };
        act64.push(activated);
    }
    let mut out = Vec::with_capacity(mlp.hidden_size);
    for r in 0..mlp.hidden_size {
        let mut y = f64_qmv_row(&mlp.down_proj, r, &act64);
        if let Some(res) = residual {
            y += f64::from(res[r]);
        }
        out.push(f64_to_f32_rne(y));
    }
    out
}

#[test]
fn swiglu_and_geglu_down_packed_match_f64_cpu_reference() {
    let _guard = flm_testkit::gpu::serial_guard();
    let dev = shared_gpu_device();
    let reg = shared_gpu_registry(&dev);
    let sg = effective_known_subgroup_size(dev.caps());
    let expects_packed_fast_path = (sg == 16 || sg == 32 || sg == 64)
        && dev.caps().subgroup.supports_basic
        && dev.caps().subgroup.supports_arithmetic;

    for (hidden, inter, seed_base) in [
        (1024_usize, 2048_usize, 0x195A_0100_u64),
        (1024, 1024, 0x195A_0200),
        (512, 6144, 0x195A_0280),
    ] {
        for use_geglu in [false, true] {
            if expects_packed_fast_path {
                assert!(
                    resolve_swiglu_down_packed_kernel(&dev, use_geglu)
                        .expect("resolve")
                        .is_some()
                );
            }
            let mlp = DenseMlp::new(
                make_seeded_quant_linear(hidden, inter, seed_base + 1, 0.6),
                make_seeded_quant_linear(hidden, inter, seed_base + 2, 0.6),
                make_seeded_quant_linear(inter, hidden, seed_base + 3, 0.6),
            )
            .with_geglu(use_geglu);

            let x = seeded_f32_vec(seed_base + 10, hidden, 1.25);
            let expected = f64_dense_mlp_reference(&mlp, &x, None);

            let upload_l0 = |lin: &QuantLinear, role: TensorRole| {
                DeviceQuantWeights::upload(
                    dev.as_ref(),
                    lin,
                    WeightRef::layer(LayerIdx::new(0), role),
                )
                .expect("upload DenseMlp weight")
            };
            let gate_w = upload_l0(&mlp.gate_proj, TensorRole::DenseGateProj);
            let up_w = upload_l0(&mlp.up_proj, TensorRole::DenseUpProj);
            let down_w = upload_l0(&mlp.down_proj, TensorRole::DenseDownProj);

            let in_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &x).expect("in_buf");
            let out_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &vec![f32::NAN; hidden])
                .expect("out_buf");
            let gate_buf = TypedBuffer::<f32>::storage(dev.as_ref(), inter).expect("gate_buf");
            let up_buf = TypedBuffer::<f32>::storage(dev.as_ref(), inter).expect("up_buf");
            let act_buf = TypedBuffer::<f32>::storage(dev.as_ref(), inter).expect("act_buf");
            let zero_idx =
                TypedBuffer::<u32>::storage_from(dev.as_ref(), &[0_u32]).expect("zero_idx");

            let kernels = DenseMlpKernels::from(reg.as_ref());
            let bindings = DenseMlpRecordBindings {
                in_x: &in_buf,
                expert_indices: &zero_idx,
                out_y: &out_buf,
                proj: DenseMlpProjBindings {
                    gate: ProjBindings::base((&gate_w).into()),
                    up: ProjBindings::base((&up_w).into()),
                    down: ProjBindings::base((&down_w).into()),
                },
                scratch: DenseMlpScratchBindings {
                    gate_buf: &gate_buf,
                    up_buf: &up_buf,
                    act_buf: Some(&act_buf),
                    lora_scratch: None,
                },
            };

            let mut cmd = CommandStream::recording(Arc::clone(&dev)).expect("recording");
            mlp.record(&mut cmd, &kernels, &bindings)
                .expect("record DenseMlp");
            if expects_packed_fast_path {
                if use_geglu && inter > MAX_FUSED_GEGLU_INTERMEDIATE_FEATURES as usize {
                    assert_eq!(cmd.dispatch_count_for(NAME_SWIGLU_DOWN_DENSE_INPLACE), 0);
                    assert_eq!(cmd.dispatch_count_for(NAME_UNFUSED_SWIGLU), 1);
                } else {
                    assert_eq!(cmd.dispatch_count_for(NAME_SWIGLU_DOWN_DENSE_INPLACE), 1);
                    assert_eq!(cmd.dispatch_count_for(NAME_UNFUSED_SWIGLU), 0);
                }
            }
            cmd.submit_async().expect("submit");
            cmd.wait().expect("wait");

            let got = out_buf.read().expect("read out_buf");
            assert!(got.iter().all(|v| v.is_finite()));
            let err = rel_l2(&got, &expected);
            assert!(
                err < PARITY_REL_L2_TOL,
                "inter={inter}, geglu={use_geglu}: rel_l2={err:.6e}"
            );
        }
    }
}

#[test]
fn qmv_packed_non_accumulating_skips_nan_rmw_and_accumulating_matches_f64() {
    let _guard = flm_testkit::gpu::serial_guard();
    let dev = shared_gpu_device();
    let reg = shared_gpu_registry(&dev);
    let in_f = 2048_usize;
    let out_f = 1024_usize;
    let lin = make_seeded_quant_linear(in_f, out_f, 0x195A_0300, 0.7);
    let x = seeded_f32_vec(0x195A_0301, in_f, 1.1);
    let res = seeded_f32_vec(0x195A_0302, out_f, 0.5);
    let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();

    let mut expected_overwrite = Vec::with_capacity(out_f);
    let mut expected_acc = Vec::with_capacity(out_f);
    for (r, &res_r) in res.iter().enumerate() {
        let base_y = f64_qmv_row(&lin, r, &x64);
        expected_overwrite.push(f64_to_f32_rne(base_y));
        expected_acc.push(f64_to_f32_rne(base_y + f64::from(res_r)));
    }

    let dw = DeviceQuantWeights::upload(dev.as_ref(), &lin, WeightRef::model(TensorRole::LmHead))
        .expect("upload qmv weights");
    let in_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &x).expect("in_buf");

    // 1. Overwrite mode (`accumulate == false`) over NaN-poisoned output buffer.
    let out_nan =
        TypedBuffer::<f32>::storage_from(dev.as_ref(), &vec![f32::NAN; out_f]).expect("out_nan");
    let mut cmd = CommandStream::recording(Arc::clone(&dev)).expect("recording");
    lin.record(
        &mut cmd,
        reg.qmv_4bit.as_ref(),
        &QmvRecordBindings {
            in_x: &in_buf,
            proj: (&dw).into(),
            out_y: &out_nan,
        },
    )
    .expect("record overwrite qmv");
    cmd.submit_async().expect("submit");
    cmd.wait().expect("wait");
    let got_overwrite = out_nan.read().expect("read overwrite");
    assert!(got_overwrite.iter().all(|v| v.is_finite()));
    assert!(rel_l2(&got_overwrite, &expected_overwrite) < PARITY_REL_L2_TOL);

    // 2. Accumulate mode (`accumulate == true`).
    let out_acc = TypedBuffer::<f32>::storage_from(dev.as_ref(), &res).expect("out_acc");
    let mut cmd_acc = CommandStream::recording(Arc::clone(&dev)).expect("recording acc");
    let out_u32 = u32::try_from(out_f).expect("fits u32") | QMV_ACCUMULATE_OUT_FLAG;
    let in_u32 = u32::try_from(in_f).expect("fits u32");
    let plan = reg.cached_or_resolve_plan(
        None,
        MatmulProjectionKind::LmHead,
        1,
        WeightScheme::Affine4 { group: QUANT_GS },
    );
    flm_model::modules::ProjDispatch {
        proj: ProjBindings::base((&dw).into()),
        lora: None,
        input: &in_buf,
        output: &out_acc,
        in_features: in_u32,
        out_features: out_u32,
    }
    .record_qmv(&mut cmd_acc, reg.qmv_4bit.as_ref(), plan)
    .expect("record accumulate qmv");
    cmd_acc.submit_async().expect("submit acc");
    cmd_acc.wait().expect("wait acc");
    let got_acc = out_acc.read().expect("read acc");
    assert!(rel_l2(&got_acc, &expected_acc) < PARITY_REL_L2_TOL);
}

fn basic_forward_params<'a>(
    kernels: &'a KernelRegistry,
    weights: &'a GraphWeights,
    state: &'a flm_model::model::ModelState,
    (h_buf, arena, out_logits): (
        &'a TypedBuffer<f32>,
        &'a TypedBuffer<u32>,
        &'a TypedBuffer<f32>,
    ),
    region_pool: Option<&'a ScratchRegionPool>,
) -> ForwardParams<'a> {
    ForwardParams {
        kernels,
        weights,
        state,
        h_buf,
        arena,
        region_pool,
        out_logits,
        hidden_clip: None,
        clip_counter_buf: None,
        out_token_id: None,
        slot_pool: None,
        profiler: None,
        taps: None,
    }
}

fn run_cpu_device_f32_forward(model: &Model, tok_id: u32, arena_words: usize) -> Vec<f32> {
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let kernels = KernelRegistry::new(Arc::clone(&cpu_dev)).expect("CpuDevice registry");
    let gw = GraphWeights::upload(model).expect("upload CpuDevice gw");
    let mut state = model.create_state();
    state
        .allocate_device(cpu_dev.as_ref(), 32)
        .expect("alloc state");
    state.decode_input_token = Some(tok_id);
    let mut h_init = vec![0.0_f32; model.config.hidden_size];
    model
        .word_embeddings
        .embed_gather(&[tok_id], None, &mut h_init)
        .expect("embed_gather");
    let h_buf = TypedBuffer::<f32>::storage_from(cpu_dev.as_ref(), &h_init).expect("h_buf");
    let arena = TypedBuffer::<u32>::storage(cpu_dev.as_ref(), arena_words).expect("arena");
    let out_buf =
        TypedBuffer::<f32>::storage(cpu_dev.as_ref(), model.config.vocab_size).expect("out_buf");
    let mut params = basic_forward_params(&kernels, &gw, &state, (&h_buf, &arena, &out_buf), None);
    params.hidden_clip = model.hidden_clip;
    let mut cmd = CommandStream::recording(cpu_dev).expect("cpu cmd");
    model
        .record_forward(&mut cmd, &params)
        .expect("record CpuDevice f32 forward");
    cmd.submit_async().expect("submit");
    cmd.wait().expect("wait");
    out_buf.read().expect("read CpuDevice f32 logits")
}

fn f64_expert_mlp(
    (up, gate, down): (&QuantLinear, &QuantLinear, &QuantLinear),
    x64: &[f64],
) -> Vec<f64> {
    let mut act = Vec::with_capacity(up.out_features);
    for i in 0..up.out_features {
        act.push(f64_silu(f64_qmv_row(gate, i, x64)) * f64_qmv_row(up, i, x64));
    }
    (0..down.out_features)
        .map(|r| f64_qmv_row(down, r, &act))
        .collect()
}

fn assert_effective_known_subgroup_size_matrix(template_caps: &DeviceCaps) {
    let mut base_caps: DeviceCaps = template_caps.clone();
    if matches!(base_caps.kind_hint, DeviceKindHint::Cpu) {
        base_caps.kind_hint = DeviceKindHint::DiscreteGpu;
    }
    base_caps.subgroup = SubgroupSupport {
        subgroup_size: 1,
        supports_basic: true,
        supports_arithmetic: true,
    };
    for wave32_arch in [
        GpuArchitecture::AmdRdna1,
        GpuArchitecture::AmdRdna2,
        GpuArchitecture::AmdRdna3,
        GpuArchitecture::Adreno,
        GpuArchitecture::NvidiaTuring,
        GpuArchitecture::NvidiaAmpereOrNewer,
        GpuArchitecture::AppleM,
    ] {
        base_caps.architecture = wave32_arch;
        assert_eq!(effective_known_subgroup_size(&base_caps), 32);
    }
    for sg16_arch in [GpuArchitecture::IntelXe2, GpuArchitecture::Mali] {
        base_caps.architecture = sg16_arch;
        assert_eq!(effective_known_subgroup_size(&base_caps), 16);
    }
    base_caps.architecture = GpuArchitecture::Generic;
    assert_eq!(effective_known_subgroup_size(&base_caps), 1);
    base_caps.architecture = GpuArchitecture::AmdRdna2;
    base_caps.kind_hint = DeviceKindHint::Cpu;
    assert_eq!(effective_known_subgroup_size(&base_caps), 1);
}

fn pack_expert_slots(
    experts: &[ExpertBundle],
    bundle_layout: &ExpertBundleLayout,
    total_slots: usize,
) -> Vec<u8> {
    let slot_bytes = bundle_layout.total_bytes as usize;
    let mut all_slot_bytes = vec![0_u8; total_slots * slot_bytes];
    for (e_idx, exp) in experts.iter().enumerate() {
        let base = e_idx * slot_bytes;
        let br = exp.as_bundle_ref();
        for (off, src) in [
            (bundle_layout.up_w_offset_words * 4, br.up_w),
            (bundle_layout.up_s_offset_bytes, br.up_s),
            (bundle_layout.up_b_offset_bytes, br.up_b),
            (bundle_layout.gate_w_offset_words * 4, br.gate_w),
            (bundle_layout.gate_s_offset_bytes, br.gate_s),
            (bundle_layout.gate_b_offset_bytes, br.gate_b),
            (bundle_layout.down_w_offset_words * 4, br.down_w),
            (bundle_layout.down_s_offset_bytes, br.down_s),
            (bundle_layout.down_b_offset_bytes, br.down_b),
        ] {
            let dst_off = base + (off as usize);
            all_slot_bytes[dst_off..dst_off + src.len()].copy_from_slice(src);
        }
    }
    all_slot_bytes
}

fn parse_tiny_cfg((nl, ne, h, inter, v): (usize, usize, usize, usize, usize)) -> ModelConfig {
    ModelConfig::from_json_str(
        &TinyModelSpec {
            num_layers: nl,
            num_experts: ne,
            hidden_size: h,
            intermediate_size: inter,
            group_size: QUANT_GS,
            vocab_size: v,
        }
        .config_json_string(),
    )
    .expect("valid TinyModelSpec")
}

fn make_gqa_cfg(
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sliding_window: usize,
) -> GqaConfig {
    GqaConfig {
        num_heads,
        num_kv_heads,
        head_dim,
        softcap: 0.0,
        sliding_window,
        rope_theta: 10_000.0,
        rope_style: RopeStyle::Neox,
        attn_output_gate: false,
        partial_rotary_factor: 1.0,
    }
}

struct MoeMr16Fixture {
    hidden: usize,
    num_experts: usize,
    x: Vec<f32>,
    routed_ids: [u32; 8],
    routed_ws: [f32; 8],
    expected_moe: Vec<f32>,
    cfg: ModelConfig,
    plan: LayerPlan,
    layer: DecoderLayer,
    bundle_layout: ExpertBundleLayout,
    total_slots: usize,
    all_slot_bytes: Vec<u8>,
}

impl MoeMr16Fixture {
    fn instantiate(&self, dev: Arc<dyn ComputeDevice>) -> Model {
        let mut spec = self.cfg.to_spec();
        spec.layers = vec![self.plan];
        let emb = make_seeded_quant_linear(self.hidden, 128, 0x195A_0606, 0.5);
        Model::new(
            dev,
            self.cfg.clone(),
            vec![self.plan],
            emb.clone(),
            vec![self.layer.clone()],
            make_seeded_rmsnorm(self.hidden, 1e-6, 0x195A_0607),
            emb,
        )
        .with_spec(spec)
    }
}

fn build_moe_mr16_fixture() -> MoeMr16Fixture {
    let (hidden, moe_inter, shared_inter, num_experts) = (2048_usize, 1536_usize, 512_usize, 8);
    let x = seeded_f32_vec(0x195A_0400, hidden, 0.9);
    let shared_up = make_seeded_quant_linear(hidden, shared_inter, 0x195A_0402, 0.5);
    let shared_gate = make_seeded_quant_linear(hidden, shared_inter, 0x195A_0403, 0.5);
    let shared_down = make_seeded_quant_linear(shared_inter, hidden, 0x195A_0404, 0.5);
    let experts: Vec<ExpertBundle> = (0..num_experts)
        .map(|e| {
            let s = 0x195A_0500 + (e as u64) * 16;
            ExpertBundle::new(
                e,
                make_seeded_quant_linear(hidden, moe_inter, s + 1, 0.5),
                make_seeded_quant_linear(hidden, moe_inter, s + 2, 0.5),
                make_seeded_quant_linear(moe_inter, hidden, s + 3, 0.5),
            )
        })
        .collect();
    let moe_block = MoeBlock::new(
        seeded_f32_vec(0x195A_0401, hidden * num_experts, 0.25),
        vec![0.0_f32; num_experts],
        shared_up.clone(),
        shared_gate.clone(),
        shared_down.clone(),
        experts.clone(),
    )
    .expect("construct MoeBlock");

    let routed_ids: [u32; 8] = [1, 3, 5, 0, 2, 4, 6, 7];
    let routed_ws: [f32; 8] = [0.32, 0.24, 0.16, 0.10, 0.08, 0.05, 0.03, 0.02];
    let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let mut expected64 = f64_expert_mlp((&shared_up, &shared_gate, &shared_down), &x64);
    for (&eid, &rw) in routed_ids.iter().zip(&routed_ws) {
        let exp = &experts[eid as usize];
        for (acc, v) in expected64.iter_mut().zip(f64_expert_mlp(
            (&exp.up_proj, &exp.gate_proj, &exp.down_proj),
            &x64,
        )) {
            *acc += f64::from(rw) * v;
        }
    }
    let mut cfg = parse_tiny_cfg((1, num_experts, hidden, shared_inter, 128));
    cfg.moe_intermediate_size = moe_inter;
    cfg.moe_shared_expert_intermediate_size = shared_inter;
    cfg.first_k_dense_replace = 0;
    cfg.num_attention_heads = 16;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 128;

    let plan = LayerPlan {
        layer_idx: LayerIdx::new(0),
        attention: AttentionKind::Gqa,
        attn_cfg: CfgIdx::new(0),
        mlp: MlpKind::Moe,
        mlp_cfg: CfgIdx::new(0),
    };
    let gqa = GqaAttention::new(
        make_gqa_cfg(16, 4, 128, 0),
        GqaProjections {
            q_proj: make_seeded_quant_linear(hidden, 2048, 0x195A_0600, 0.5),
            k_proj: make_seeded_quant_linear(hidden, 512, 0x195A_0601, 0.5),
            v_proj: make_seeded_quant_linear(hidden, 512, 0x195A_0602, 0.5),
            o_proj: make_seeded_quant_linear(2048, hidden, 0x195A_0603, 0.5),
            q_norm: None,
            k_norm: None,
        },
    );
    let bundle_layout = ExpertBundleLayout::new(
        QuantScheme::Affine4Bit {
            group_size: QUANT_GS,
        },
        hidden,
        moe_inter,
    )
    .expect("bundle layout");
    let total_slots = num_experts + 1;
    let all_slot_bytes = pack_expert_slots(&experts, &bundle_layout, total_slots);
    MoeMr16Fixture {
        hidden,
        num_experts,
        x,
        routed_ids,
        routed_ws,
        expected_moe: expected64.into_iter().map(f64_to_f32_rne).collect(),
        cfg,
        plan,
        layer: DecoderLayer {
            layer_idx: LayerIdx::new(0),
            plan,
            input_layernorm: make_seeded_rmsnorm(hidden, 1e-6, 0x195A_0604),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Gqa(gqa),
            post_attention_layernorm: make_seeded_rmsnorm(hidden, 1e-6, 0x195A_0605),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Moe(moe_block),
            prerouter: None,
        },
        bundle_layout,
        total_slots,
        all_slot_bytes,
    }
}

#[test]
fn effective_known_subgroup_size_and_moe_mr16_vulkan_and_wgpu_parity() {
    let _guard = flm_testkit::gpu::serial_guard();
    let vk_dev = shared_gpu_device();
    assert_effective_known_subgroup_size_matrix(vk_dev.caps());

    let is_hw_gpu = !matches!(vk_dev.caps().kind_hint, DeviceKindHint::Cpu);
    let mut devices: Vec<(&str, Arc<dyn ComputeDevice>)> = vec![("vulkan", vk_dev)];
    if is_hw_gpu {
        match WgpuDevice::new() {
            Ok(wgpu_raw) => devices.push(("wgpu", Arc::new(wgpu_raw))),
            Err(err) => tracing::warn!(error = %err, "WgpuDevice unavailable during MoE MR16 test"),
        }
    }
    let fx = build_moe_mr16_fixture();

    for (backend_label, dev) in devices {
        let kernels = if backend_label == "vulkan" {
            shared_gpu_registry(&dev)
        } else {
            Arc::new(KernelRegistry::new(Arc::clone(&dev)).expect("compile wgpu registry"))
        };
        let model = fx.instantiate(Arc::clone(&dev));
        let eff_sg = effective_known_subgroup_size(dev.caps());
        let expects_mr16 = (eff_sg == 16 || eff_sg == 32 || eff_sg == 64)
            && dev.caps().subgroup.supports_basic
            && dev.caps().subgroup.supports_arithmetic;

        for residency in [ExpertResidency::Static, ExpertResidency::Streaming] {
            let is_stream = matches!(residency, ExpertResidency::Streaming);
            if is_stream
                && u64::try_from(fx.all_slot_bytes.len()).expect("fits u64")
                    > dev.caps().max_storage_buffer_range
            {
                continue;
            }
            let gw = GraphWeights::upload_with_residency(&model, residency).expect("upload gw");
            let mut state = model.create_state();
            state
                .allocate_device(dev.as_ref(), 16)
                .expect("alloc state");

            let h_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &vec![0.0_f32; fx.hidden])
                .expect("h_buf");
            let arena = TypedBuffer::<u32>::storage(dev.as_ref(), 262_144).expect("arena");
            let region_pool = ScratchRegionPool::new();
            let m_in_buf = model
                .layer_m_in_buffer(&arena, Some(&region_pool))
                .expect("m_in");
            m_in_buf
                .write(bytemuck::cast_slice(&fx.x))
                .expect("write m_in");
            let out_logits = TypedBuffer::<f32>::storage(dev.as_ref(), 128).expect("out_logits");
            let router_idx =
                TypedBuffer::<u32>::storage_from(dev.as_ref(), &fx.routed_ids).expect("router_idx");
            let router_w =
                TypedBuffer::<f32>::storage_from(dev.as_ref(), &fx.routed_ws).expect("router_w");

            let slot_arena_opt = is_stream.then(|| {
                let words: &[u32] = bytemuck::cast_slice(&fx.all_slot_bytes);
                TypedBuffer::<u32>::storage_from(dev.as_ref(), words).expect("slot arena")
            });
            let indirection_opt = is_stream.then(|| {
                let ind: Vec<u32> = (0..u32::try_from(fx.num_experts).expect("u32")).collect();
                TypedBuffer::<u32>::storage_from(dev.as_ref(), &ind).expect("indirection")
            });
            let sp_binding =
                slot_arena_opt
                    .as_ref()
                    .zip(indirection_opt.as_ref())
                    .map(|(sb, ind)| SlotPoolBinding {
                        arena: sb,
                        indirection: ind,
                        slot_stride_words: fx.bundle_layout.total_bytes.div_euclid(4),
                        total_slots: u32::try_from(fx.total_slots).expect("fits u32"),
                        bundle: fx.bundle_layout,
                        window_base_slot: 0,
                        window_slot_count: u32::try_from(fx.num_experts).expect("fits u32"),
                        chunks: &[],
                    });

            let mut params = basic_forward_params(
                &kernels,
                &gw,
                &state,
                (&h_buf, &arena, &out_logits),
                Some(&region_pool),
            );
            params.slot_pool = sp_binding;

            let mut cmd = CommandStream::recording(Arc::clone(&dev)).expect("recording");
            let l0 = LayerIdx::new(0);
            model
                .record_layer_shared_expert(&mut cmd, &params, l0)
                .expect("shared");
            model
                .record_layer_routed_moe_finish(&mut cmd, &params, l0, &router_idx, &router_w)
                .expect("routed");
            if expects_mr16 {
                assert!(cmd.dispatch_count_for(ID_GATHER_QMV_4BIT_MR16.as_str()) > 0);
                assert!(cmd.dispatch_count_for(ID_SWIGLU_DOWN_PROJ_MR16.as_str()) > 0);
            }
            cmd.submit_async().expect("submit");
            cmd.wait().expect("wait");

            let got = h_buf.read().expect("read moe residual output");
            let err_f64 = rel_l2(&got, &fx.expected_moe);
            assert!(
                err_f64 < PARITY_REL_L2_TOL,
                "{backend_label} ({residency:?}): {err_f64:.6e}"
            );
        }
    }
}

fn run_two_stage_gpu_sample(
    dev: &Arc<dyn ComputeDevice>,
    reg: &KernelRegistry,
    logits: &[f32],
    params: &StochasticSampleParams,
) -> (TokenId, usize, usize) {
    let logits_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), logits).expect("logits_buf");
    let out_tok = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[u32::MAX]).expect("out_tok");
    let dev_state = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[0_u32, 0_u32]).expect("state");

    let mut cmd = CommandStream::recording(Arc::clone(dev)).expect("recording");
    let out = try_record_stochastic_sample_two_stage(&mut cmd, &logits_buf, params)
        .expect("record two-stage")
        .expect("must activate");
    let sr = SampleReduceParams {
        num_candidates: out.num_candidates,
        temperature: params.temperature,
        random_u: 0.0,
        ring_slot: 0,
    };
    let binds: [&dyn gpu_compute::Binding; 4] = [
        &out.candidate_logits,
        &out.candidate_indices,
        &out_tok,
        &dev_state,
    ];
    cmd.dispatch_with(
        reg.sample_reduce.as_ref(),
        Dispatch::linear(1),
        &binds,
        bytemuck::bytes_of(&sr),
    )
    .expect("dispatch sample_reduce");
    let (s1_wgs, s2_wgs) = (
        cmd.workgroups_launched_for(ID_STOCHASTIC_SAMPLE_STAGE1.as_str()),
        cmd.workgroups_launched_for(ID_STOCHASTIC_SAMPLE.as_str()),
    );
    assert_eq!(cmd.dispatch_count_for(ID_SAMPLE_REDUCE.as_str()), 1);
    cmd.submit_async().expect("submit");
    cmd.wait().expect("wait");
    (
        TokenId::new(out_tok.read().expect("read")[0]),
        s1_wgs,
        s2_wgs,
    )
}

fn make_stoch_params(
    size: u32,
    temperature: f32,
    (top_k, top_p): (u32, f32),
    (base_seed, draw): (u64, u64),
) -> StochasticSampleParams {
    let [s_lo, s_hi]: [u32; 2] = bytemuck::cast(derive_step_seed(base_seed, draw).to_le_bytes());
    StochasticSampleParams {
        size,
        temperature,
        top_k,
        top_p,
        seed_lo: u32::from_le(s_lo),
        seed_hi: u32::from_le(s_hi),
    }
}

#[test]
fn two_stage_256wg_stochastic_sample_exact_parity_and_distribution() {
    let _guard = flm_testkit::gpu::serial_guard();
    let dev = shared_gpu_device();
    let reg = shared_gpu_registry(&dev);

    let vocab_large = 65_536_usize;
    let mut logits_large = seeded_f32_vec(0x195A_0700, vocab_large, 3.0);
    for (k, idx) in (0..30_usize).map(|k| (k, k * 2_111 + 17)) {
        logits_large[idx] = 10.0 - 0.15 * f32::from(u8::try_from(k).expect("fits u8"));
    }
    let size_u32 = u32::try_from(vocab_large).expect("fits u32");

    for (top_k, top_p, expected_s2_wgs, seeds) in [
        (24_u32, 0.85_f32, 1_usize, 32_u64),
        (0, 1.0, STOCHASTIC_STAGE1_WORKGROUPS as usize, 16),
        (0, 0.90, 1, 16),
    ] {
        for draw in 0..seeds {
            let params = make_stoch_params(size_u32, 0.75, (top_k, top_p), (0x195A_7777, draw));
            let (gpu_tok, s1_wgs, s2_wgs) =
                run_two_stage_gpu_sample(&dev, &reg, &logits_large, &params);
            let (gpu_tok_repeat, _, _) =
                run_two_stage_gpu_sample(&dev, &reg, &logits_large, &params);
            let cpu_tok = stochastic_sample_cpu(&logits_large, &params).expect("cpu sample");
            assert_eq!(s1_wgs, STOCHASTIC_STAGE1_WORKGROUPS as usize);
            assert_eq!(s2_wgs, expected_s2_wgs);
            assert_eq!(
                gpu_tok, gpu_tok_repeat,
                "2-stage draw must be deterministic"
            );
            assert_eq!(
                gpu_tok, cpu_tok,
                "mismatch for top_k={top_k}, top_p={top_p}, draw={draw}"
            );
        }
    }

    let mut tied_logits = vec![-12.0_f32; 4_096];
    for slot in &mut tied_logits[0..96] {
        *slot = 9.25;
    }
    for draw in 0..8_u64 {
        let params = make_stoch_params(4_096, 0.8, (16, 0.9), (0x195A_8888, draw));
        let (gpu_tok, _, _) = run_two_stage_gpu_sample(&dev, &reg, &tied_logits, &params);
        let cpu_tok = stochastic_sample_cpu(&tied_logits, &params).expect("tied cpu sample");
        assert_eq!(gpu_tok, cpu_tok, "tie-overflow fallback must match CPU");
    }

    let dist_vocab = 2_048_usize;
    let dist_base = seeded_f32_vec(0x195A_0900, dist_vocab, 3.5);
    let opts = SamplingOptions {
        temperature: 0.7,
        top_k: Some(12),
        top_p: Some(0.80),
        greedy: false,
        ..SamplingOptions::greedy()
    };
    let mut host_logits = dist_base.clone();
    let mut pipeline = LogitSamplerPipeline::new(dist_vocab);
    let stages = pipeline.apply_chain(&mut host_logits, &[], None, &opts.to_sampling_params());
    assert!(stages > 0);
    let max_h = host_logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = host_logits
        .iter()
        .map(|&v| {
            if v.is_finite() {
                f64::from(v - max_h).exp()
            } else {
                0.0
            }
        })
        .collect();
    let total_w: f64 = weights.iter().sum();

    let mut counts = vec![0_u32; dist_vocab];
    let dist_size = u32::try_from(dist_vocab).expect("fits u32");
    for draw in 0..DIST_DRAWS {
        let params = make_stoch_params(dist_size, 0.7, (12, 0.80), (0x195A_9999, u64::from(draw)));
        let (tok, _, _) = run_two_stage_gpu_sample(&dev, &reg, &dist_base, &params);
        counts[tok.get() as usize] += 1;
    }
    for (idx, (&cnt, &w)) in counts.iter().zip(&weights).enumerate() {
        if w == 0.0 {
            assert_eq!(cnt, 0, "masked-out token {idx} must never be sampled");
            continue;
        }
        let expected = w / total_w;
        let observed = f64::from(cnt) / f64::from(DIST_DRAWS);
        let sigma = (expected * (1.0 - expected) / f64::from(DIST_DRAWS)).sqrt();
        assert!(
            (observed - expected).abs() <= DIST_SIGMAS * sigma,
            "token {idx}: observed {observed:.4} outside {expected:.4} +- {:.4}",
            DIST_SIGMAS * sigma
        );
    }
}

fn repack_linear(lin: QuantLinear) -> QuantLinear {
    let tile = try_repack_resident_quant_linear_4x8(&lin)
        .expect("repack_resident_quant_linear_4x8")
        .expect("tile must be produced for 64-aligned Affine4 projection");
    lin.with_repacked_tile_4x8(tile)
}

fn build_gemma4_test_model(device: Arc<dyn ComputeDevice>, repack_host: bool) -> Model {
    const H: usize = 64;
    const INTER: usize = 128;
    const V: usize = 512;
    const PLE: usize = 64;
    const NL: usize = 2;

    let ql = |in_f: usize, out_f: usize, seed: u64, boost: f32| -> QuantLinear {
        let raw = make_seeded_quant_linear(in_f, out_f, seed, boost);
        if repack_host { repack_linear(raw) } else { raw }
    };

    let mut cfg = parse_tiny_cfg((NL, 2, H, INTER, V));
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 1;
    cfg.head_dim = 32;
    cfg.max_position_embeddings = 128;
    cfg.tie_word_embeddings = true;

    let mut plans = Vec::with_capacity(NL);
    let mut layers = Vec::with_capacity(NL);
    let mut g4_layers = Vec::with_capacity(NL);

    for l in 0..NL {
        let seed = 0x195A_A000 + (l as u64) * 32;
        let plan = LayerPlan {
            layer_idx: LayerIdx::new(l),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        };
        let mut gqa = GqaAttention::new(
            make_gqa_cfg(2, 1, 32, if l == 0 { 64 } else { 0 }),
            GqaProjections {
                q_proj: ql(H, H, seed + 1, 0.5),
                k_proj: ql(H, 32, seed + 2, 0.5),
                v_proj: ql(H, 32, seed + 3, 0.5),
                o_proj: ql(H, H, seed + 4, 0.5),
                q_norm: Some(make_seeded_rmsnorm(32, 1e-6, seed + 5)),
                k_norm: Some(make_seeded_rmsnorm(32, 1e-6, seed + 6)),
            },
        );
        gqa.v_norm_eps = Some(1e-6);
        let dense = DenseMlp::new(
            ql(H, INTER, seed + 7, 0.5),
            ql(H, INTER, seed + 8, 0.5),
            ql(INTER, H, seed + 9, 0.5),
        )
        .with_geglu(true);

        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: make_seeded_rmsnorm(H, 1e-6, seed + 10),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Gqa(gqa),
            post_attention_layernorm: make_seeded_rmsnorm(H, 1e-6, seed + 11),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Dense(Box::new(dense)),
            prerouter: None,
        });
        g4_layers.push(Gemma4LayerExt {
            pre_feedforward_layernorm: make_seeded_rmsnorm(H, 1e-6, seed + 12),
            post_feedforward_layernorm: make_seeded_rmsnorm(H, 1e-6, seed + 13),
            kv_shared_from: (l == 1).then_some(0),
            per_layer_input_gate: Some(ql(H, PLE, seed + 14, 0.5)),
            per_layer_projection: Some(ql(PLE, H, seed + 15, 0.5)),
            post_per_layer_input_norm: Some(make_seeded_rmsnorm(H, 1e-6, seed + 16)),
            layer_scalar: Some(0.95),
        });
        plans.push(plan);
    }

    let embed_head = ql(H, V, 0x195A_B001, 0.45);
    let mut spec = cfg.to_spec();
    spec.layers.clone_from(&plans);
    Model::new(
        device,
        cfg,
        plans,
        embed_head.clone(),
        layers,
        make_seeded_rmsnorm(H, 1e-6, 0x195A_B002),
        embed_head,
    )
    .with_spec(spec)
    .with_gemma4_ext(Gemma4ModelExt {
        embed_scale: 8.0,
        final_logit_softcap: Some(30.0),
        per_layer_embed: Some(Gemma4PerLayerInput {
            ple_dim: PLE,
            num_layers: NL,
            embed_tokens_per_layer: ql(NL * PLE, V, 0x195A_B003, 0.35),
            per_layer_model_projection: ql(H, NL * PLE, 0x195A_B004, 0.35),
            per_layer_projection_norm: make_seeded_rmsnorm(PLE, 1e-6, 0x195A_B005),
        }),
        layers: g4_layers,
    })
}

#[test]
fn gemma4_gpu_decode_in_token_id_geglu_profiler_and_host_heap_trim() {
    let _guard = flm_testkit::gpu::serial_guard();
    let dev = shared_gpu_device();

    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let cpu_model = build_gemma4_test_model(Arc::clone(&cpu_dev), true);
    assert!(cpu_model.lm_head.repacked_tile_4x8().is_some());

    let gpu_model = build_gemma4_test_model(Arc::clone(&dev), true);
    assert!(gpu_model.lm_head.repacked_tile_4x8().is_none());
    if let MlpModule::Dense(ref d0) = gpu_model.layers[0].mlp {
        assert!(d0.gate_proj.repacked_tile_4x8().is_none());
        assert!(d0.down_proj.repacked_tile_4x8().is_none());
    }
    let gw = gpu_model.ensure_graph_weights().expect("upload Gemma-4 gw");
    assert!(!gpu_model.lm_head.w_q.has_fallback());

    let tok_id = 23_u32;
    let mut cpu_state = cpu_model.create_state();
    let mut q8_cpu_logits = vec![0.0_f32; 512];
    cpu_model
        .forward(&[tok_id], &mut cpu_state, &mut q8_cpu_logits)
        .expect("cpu fwd");
    let f32_ref_model = build_gemma4_test_model(Arc::clone(&cpu_dev), false);
    let f32_cpu_logits = run_cpu_device_f32_forward(&f32_ref_model, tok_id, 65_536);

    let kernels = Arc::clone(
        gpu_model
            .cached_kernels
            .get_or_init(|| shared_gpu_registry(&dev)),
    );
    let mut m_state = gpu_model.create_state();
    m_state
        .allocate_device(dev.as_ref(), 32)
        .expect("alloc state");
    m_state.decode_input_token = Some(tok_id);

    let mut h_init = vec![0.0_f32; 64];
    gpu_model
        .word_embeddings
        .embed_gather(&[tok_id], None, &mut h_init)
        .expect("embed");
    let h_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &h_init).expect("h_buf");
    let out_logits_buf = TypedBuffer::<f32>::storage(dev.as_ref(), 512).expect("out_logits");

    let arena_weak_probe;
    {
        let scoped_arena = TypedBuffer::<u32>::storage(dev.as_ref(), 65_536).expect("arena");
        let scoped_in_tok = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[tok_id]).expect("tok");
        arena_weak_probe = Arc::downgrade(scoped_arena.device_buffer());
        register_arena_in_token_id_buf(scoped_arena.device_buffer(), &scoped_in_tok);
        assert!(lookup_arena_in_token_id_buf(scoped_arena.device_buffer()).is_some());

        let ple_scratch_opt = gw.gemma4().and_then(|g| g.ple.as_ref()).map(|ple_w| {
            ple_w
                .decode_scratch_for_arena(&dev, scoped_arena.device_buffer(), 64)
                .expect("ple")
        });
        if let Some(ref sc) = ple_scratch_opt {
            sc.token_id_buf.write(&[0_u32]).expect("write zero");
        }

        let region_pool = ScratchRegionPool::new();
        let profiler = DecodeProfiler::new();
        let mut params = basic_forward_params(
            &kernels,
            &gw,
            &m_state,
            (&h_buf, &scoped_arena, &out_logits_buf),
            Some(&region_pool),
        );
        params.hidden_clip = gpu_model.hidden_clip;
        params.profiler = dev.caps().supports_timestamps.then_some(&profiler);
        let mut cmd = CommandStream::recording(Arc::clone(&dev)).expect("recording");
        gpu_model
            .record_forward(&mut cmd, &params)
            .expect("record Gemma-4 forward");
        if let Some(ref sc) = ple_scratch_opt {
            assert_eq!(sc.token_id_buf.read().expect("read")[0], 0_u32);
        }
        cmd.submit_async().expect("submit");
        cmd.wait().expect("wait");

        if dev.caps().supports_timestamps {
            let queries: Vec<(String, f64)> =
                (0..64_u32).map(|i| (String::new(), f64::from(i))).collect();
            let summary = profiler.summarize(&queries);
            assert!(summary[KEY_ATTENTION] > 0.0, "missing TS_ATTN: {summary:?}");
            assert!(summary[KEY_DENSE] > 0.0, "missing TS_DENSE: {summary:?}");
        }
    }
    assert_eq!(arena_weak_probe.strong_count(), 0);
    let gpu_logits = out_logits_buf.read().expect("read Gemma-4 GPU logits");
    let max_f32_diff = gpu_logits
        .iter()
        .zip(&f32_cpu_logits)
        .fold(0.0_f32, |m, (&g, &c)| m.max((g - c).abs()));
    assert!(
        max_f32_diff < GEMMA4_F32_LOGIT_ABS_TOL,
        "max_f32_diff={max_f32_diff:.6}"
    );
    let (mut dot, mut ng, mut nc) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&g, &c) in gpu_logits.iter().zip(&q8_cpu_logits) {
        dot += f64::from(g) * f64::from(c);
        ng += f64::from(g) * f64::from(g);
        nc += f64::from(c) * f64::from(c);
    }
    let cos_sim = dot / (ng.sqrt() * nc.sqrt()).max(1e-12);
    assert!(cos_sim > GEMMA4_Q8_MIN_COS_SIM, "cos_sim={cos_sim:.8}");

    let mut sess = SessionState::from_model_state(gpu_model.create_state());
    sess.set_sampling_options(SamplingOptions {
        temperature: 0.7,
        top_k: Some(16),
        top_p: Some(0.9),
        greedy: false,
        seed: Some(0x195A_C0DE),
        ..SamplingOptions::greedy()
    });
    let mut step_logits = vec![0.0_f32; 512];
    decode_step(&gpu_model, 7, &mut sess, &mut step_logits).expect("Gemma-4 decode_step 0");
    decode_step(&gpu_model, 11, &mut sess, &mut step_logits).expect("Gemma-4 decode_step 1");
    assert!(
        sess.last_sampled_token.is_some_and(|t| t < 512),
        "Gemma-4 inline 2-stage stochastic GPU decode must produce a valid vocabulary token"
    );
}
