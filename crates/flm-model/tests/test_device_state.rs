// verification-level: V5
//! Tests for L13.3 (GPU record paths for modules) and L13.4 (device-resident KV cache and recurrent state).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind};
use flm_model::{
    constants::{
        DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, KDA_CONV_STATE_FRAMES, KDA_HEAD_DIM, KDA_PROJ_DIM,
        MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_QK_ROPE_HEAD_DIM, NIBBLES_PER_U32,
        NUM_ATTENTION_HEADS, QUANT_GROUP_SIZE, RMS_NORM_EPS_DEFAULT,
    },
    model::{LayerState, ModelState},
    modules::{
        ProjBindings, QuantProjBindings,
        dense_mlp::{
            DenseMlp, DenseMlpKernels, DenseMlpProjBindings, DenseMlpRecordBindings,
            DenseMlpScratchBindings,
        },
        kda::{
            ConvChannelBindings, KdaAttention, KdaConvChannels, KdaConvState, KdaGateBindings,
            KdaOutNormBindings, KdaProjBindings, KdaRawBindings, KdaRecordBindings,
            KdaRecordKernels, KdaRecurrentState, KdaSsmBindings,
        },
        linear::QuantLinear,
        mla::{MlaAttention, MlaKvCache, MlaRecordBindings, MlaRecordKernels, MlaRecordParams},
        moe::{
            MoeBlock, MoeExpertBindings, MoeKernels, MoeRecordBindings, MoeRouterBindings,
            MoeScratchBindings, MoeSharedExpertBindings,
        },
        norm::RmsNorm,
    },
};
use flm_ops::registry::KernelRegistry;
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, TOL_STREAMING_EQUIVALENCE, assert_rel_l2};
use gpu_compute::{
    CommandStream, ComputeDevice, DeviceAlloc, Result as DeviceResult, TypedBuffer, vulkan::Context,
};

const TEST_SEQ_LEN: usize = 16;
const TEST_POS: usize = 0;

fn setup_context() -> Option<(Arc<dyn ComputeDevice>, KernelRegistry)> {
    let ctx: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            tracing::trace!("No GPU context available: {err}");
            return None;
        }
    };
    let device_ctx = Arc::clone(&ctx);
    let registry = match KernelRegistry::new(device_ctx) {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!("KernelRegistry::new failed: {err}");
            return None;
        }
    };
    Some((ctx, registry))
}

#[test]
fn test_mla_kv_cache_host_operations() {
    let mut cache = MlaKvCache::new();
    assert_eq!(cache.len(), 0);
    assert!(cache.is_empty());

    let latent = vec![0.5f32; MLA_KV_LORA_RANK];
    let k_pe = vec![0.25f32; MLA_QK_ROPE_HEAD_DIM];

    cache.push(&latent, &k_pe);
    assert_eq!(cache.len(), 1);
    assert!(!cache.is_empty());
    assert!((f64::from(cache.entries[0].latent[0]) - 0.5).abs() <= TOL_STREAMING_EQUIVALENCE);
    assert!((f64::from(cache.entries[0].k_pe[0]) - 0.25).abs() <= TOL_STREAMING_EQUIVALENCE);

    cache.reset();
    assert_eq!(cache.len(), 0);
    assert!(cache.is_empty());
}

#[test]
fn test_mla_kv_cache_device_allocation_compressed_footprint_l13_4() {
    let Some((ctx, _reg)) = setup_context() else {
        return;
    };

    let mut cache = MlaKvCache::new();
    cache
        .allocate_device(ctx.as_ref(), TEST_SEQ_LEN)
        .expect("allocate device buffer");

    let buf = cache.device_buffer().expect("buffer exists");
    // Under L13.4 & docs/design/numerics_and_quant.md §6.7.6, compressed latent cache is 576 floats/token (8.9x smaller than 5120)
    let expected_floats = TEST_SEQ_LEN * MLA_LATENT_CACHE_DIM;
    assert_eq!(buf.len(), expected_floats);

    // Push token and verify host and device sync
    let latent = vec![1.23f32; MLA_KV_LORA_RANK];
    let k_pe = vec![4.56f32; MLA_QK_ROPE_HEAD_DIM];
    cache.push(&latent, &k_pe);

    assert_eq!(cache.len(), 1);

    // Round-trip from device back to a new cache
    let mut synced_cache = MlaKvCache::new();
    synced_cache.device_buffer = cache.device_buffer.clone();
    synced_cache.max_seq_len = cache.max_seq_len;
    synced_cache.sync_from_device(1).expect("sync from device");

    assert_eq!(synced_cache.len(), 1);
    assert!(
        (f64::from(synced_cache.entries[0].latent[0]) - 1.23).abs() <= TOL_STREAMING_EQUIVALENCE
    );
    assert!((f64::from(synced_cache.entries[0].k_pe[0]) - 4.56).abs() <= TOL_STREAMING_EQUIVALENCE);

    // Reset device buffer
    cache.reset_device().expect("reset device");
    assert_eq!(cache.len(), 0);
}

#[test]
fn test_kda_conv_and_recurrent_device_allocation_l13_4() {
    let Some((ctx, _reg)) = setup_context() else {
        return;
    };

    // 1. KdaConvState device allocation
    let mut conv = KdaConvState::new();
    conv.allocate_device(ctx.as_ref())
        .expect("conv allocate_device");
    let conv_buf = conv.device_buffer().expect("conv device buffer");
    assert_eq!(conv_buf.len(), KDA_CONV_STATE_FRAMES * KDA_PROJ_DIM);

    // Modify conv buffer and round-trip
    conv.buffer[0] = 7.89;
    conv.sync_to_device().expect("conv sync_to_device");
    conv.buffer[0] = 0.0;
    conv.sync_from_device().expect("conv sync_from_device");
    assert!((f64::from(conv.buffer[0]) - 7.89).abs() <= TOL_STREAMING_EQUIVALENCE);

    // 2. KdaRecurrentState device allocation
    let mut ssm = KdaRecurrentState::new();
    ssm.allocate_device(ctx.as_ref())
        .expect("ssm allocate_device");
    let ssm_buf = ssm.device_state().expect("ssm device state");
    let expected_ssm_len = NUM_ATTENTION_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM;
    assert_eq!(ssm_buf.len(), expected_ssm_len);

    ssm.state[0] = 9.87;
    ssm.sync_to_device().expect("ssm sync_to_device");
    ssm.state[0] = 0.0;
    ssm.sync_from_device().expect("ssm sync_from_device");
    assert!((f64::from(ssm.state[0]) - 9.87).abs() <= TOL_STREAMING_EQUIVALENCE);
}

#[test]
fn test_model_state_device_allocation_all_layers_l13_4() {
    let Some((ctx, _reg)) = setup_context() else {
        return;
    };

    let plans = vec![
        LayerPlan {
            layer_idx: LayerIdx(0),
            attention: AttentionKind::Mla,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        },
        LayerPlan {
            layer_idx: LayerIdx(1),
            attention: AttentionKind::Kda,
            attn_cfg: CfgIdx::new(1),
            mlp: MlpKind::Moe,
            mlp_cfg: CfgIdx::new(1),
        },
    ];

    let mut model_state = ModelState::from_plans(&plans);
    model_state
        .allocate_device(ctx.as_ref(), TEST_SEQ_LEN)
        .expect("allocate device for model state");

    // Check layer 0 (MLA)
    match &model_state.layers[0] {
        LayerState::Mla(cache) => {
            let buf = cache.device_buffer().expect("mla device buffer");
            assert_eq!(buf.len(), TEST_SEQ_LEN * MLA_LATENT_CACHE_DIM);
        }
        _ => panic!("Expected MLA layer"),
    }

    // Check layer 1 (KDA)
    match &model_state.layers[1] {
        LayerState::Kda {
            conv_q,
            conv_k,
            conv_v,
            ssm,
        } => {
            assert!(conv_q.device_buffer().is_some());
            assert!(conv_k.device_buffer().is_some());
            assert!(conv_v.device_buffer().is_some());
            assert!(ssm.device_state().is_some());
        }
        _ => panic!("Expected KDA layer"),
    }
}

#[test]
fn test_dense_mlp_record_into_command_list_l13_3() {
    let Some((ctx, reg)) = setup_context() else {
        return;
    };

    let hidden_size = HIDDEN_SIZE;
    let intermediate_size = DENSE_INTERMEDIATE_SIZE;

    let gate_proj = QuantLinear::zeros(hidden_size, intermediate_size);
    let up_proj = QuantLinear::zeros(hidden_size, intermediate_size);
    let down_proj = QuantLinear::zeros(intermediate_size, hidden_size);
    let mlp = DenseMlp::new(gate_proj, up_proj, down_proj);

    let in_x = ctx.storage::<f32>(hidden_size).expect("in_x");
    let gate_buf = ctx.storage::<f32>(intermediate_size).expect("gate_buf");
    let up_buf = ctx.storage::<f32>(intermediate_size).expect("up_buf");
    let expert_indices = ctx.storage::<u32>(1).expect("expert_indices");
    expert_indices.write(&[0u32]).expect("write expert_indices");
    let out_y = ctx.storage::<f32>(hidden_size).expect("out_y");

    let (gate_w_q, gate_scales, gate_biases) =
        alloc_quant_buffers(ctx.as_ref(), intermediate_size, hidden_size).expect("gate buffers");
    let (up_w_q, up_scales, up_biases) =
        alloc_quant_buffers(ctx.as_ref(), intermediate_size, hidden_size).expect("up buffers");
    let (down_w_q, down_scales, down_biases) =
        alloc_quant_buffers(ctx.as_ref(), hidden_size, intermediate_size).expect("down buffers");

    let bindings = DenseMlpRecordBindings {
        in_x: &in_x,
        expert_indices: &expert_indices,
        out_y: &out_y,
        proj: DenseMlpProjBindings {
            gate: ProjBindings::base(QuantProjBindings::separate_f32(
                &gate_w_q,
                &gate_scales,
                &gate_biases,
            )),
            up: ProjBindings::base(QuantProjBindings::separate_f32(
                &up_w_q, &up_scales, &up_biases,
            )),
            down: ProjBindings::base(QuantProjBindings::separate_f32(
                &down_w_q,
                &down_scales,
                &down_biases,
            )),
        },
        scratch: DenseMlpScratchBindings {
            gate_buf: &gate_buf,
            up_buf: &up_buf,
            act_buf: None,
            lora_scratch: None,
        },
    };

    let kernels = DenseMlpKernels::from(&reg);

    let in_x_data = vec![0.5f32; hidden_size];
    in_x.write(&in_x_data).expect("write in_x");

    let mut cmd = CommandStream::recording(Arc::clone(&ctx)).expect("command list");
    mlp.record(&mut cmd, &kernels, &bindings)
        .expect("record dense mlp");
    cmd.submit_and_wait().expect("submit and wait dense mlp");

    let mut gpu_out = vec![0.0f32; hidden_size];
    out_y.read_into(&mut gpu_out).expect("read out_y");
    let mut cpu_out = vec![0.0f32; hidden_size];
    mlp.forward(&in_x_data, &mut cpu_out);
    assert_rel_l2(&gpu_out, &cpu_out, TOL_CPU_GPU_F32);
}

fn alloc_quant_buffers(
    ctx: &dyn ComputeDevice,
    out_features: usize,
    in_features: usize,
) -> DeviceResult<(TypedBuffer<u32>, TypedBuffer<f32>, TypedBuffer<f32>)> {
    let total = out_features * in_features;
    let w_q = ctx.storage::<u32>(total.div_ceil(NIBBLES_PER_U32))?;
    let scales = ctx.storage::<f32>(total.div_ceil(QUANT_GROUP_SIZE))?;
    let biases = ctx.storage::<f32>(total.div_ceil(QUANT_GROUP_SIZE))?;
    Ok((w_q, scales, biases))
}

fn create_test_moe(
    hidden_size: usize,
    moe_intermediate_size: usize,
    num_experts: usize,
) -> MoeBlock {
    let router_weight = vec![0.0f32; num_experts * hidden_size];
    let router_bias = vec![0.0f32; num_experts];
    let shared_gate = QuantLinear::zeros(hidden_size, moe_intermediate_size);
    let shared_up = QuantLinear::zeros(hidden_size, moe_intermediate_size);
    let shared_down = QuantLinear::zeros(moe_intermediate_size, hidden_size);

    let experts = (0..num_experts)
        .map(|i| {
            flm_model::modules::moe::ExpertBundle::new(
                i,
                QuantLinear::zeros(hidden_size, moe_intermediate_size),
                QuantLinear::zeros(hidden_size, moe_intermediate_size),
                QuantLinear::zeros(moe_intermediate_size, hidden_size),
            )
        })
        .collect();

    MoeBlock::new(
        router_weight,
        router_bias,
        shared_up,
        shared_gate,
        shared_down,
        experts,
    )
    .expect("valid test MoE dimensions")
}

struct MoeTestBuffers {
    in_x: TypedBuffer<f32>,
    in_logits: TypedBuffer<f32>,
    expert_bias: TypedBuffer<f32>,
    selected_indices: TypedBuffer<u32>,
    selected_weights: TypedBuffer<f32>,
    shared_expert_indices: TypedBuffer<u32>,
    expert_gate_buf: TypedBuffer<f32>,
    expert_up_buf: TypedBuffer<f32>,
    expert_out_buf: TypedBuffer<f32>,
    out_y: TypedBuffer<f32>,
    expert_gate_w_q: TypedBuffer<u32>,
    expert_gate_scales: TypedBuffer<f32>,
    expert_gate_biases: TypedBuffer<f32>,
    expert_up_w_q: TypedBuffer<u32>,
    expert_up_scales: TypedBuffer<f32>,
    expert_up_biases: TypedBuffer<f32>,
    expert_down_w_q: TypedBuffer<u32>,
    expert_down_scales: TypedBuffer<f32>,
    expert_down_biases: TypedBuffer<f32>,
    shared_gate_w_q: TypedBuffer<u32>,
    shared_gate_scales: TypedBuffer<f32>,
    shared_gate_biases: TypedBuffer<f32>,
    shared_up_w_q: TypedBuffer<u32>,
    shared_up_scales: TypedBuffer<f32>,
    shared_up_biases: TypedBuffer<f32>,
    shared_down_w_q: TypedBuffer<u32>,
    shared_down_scales: TypedBuffer<f32>,
    shared_down_biases: TypedBuffer<f32>,
    shared_gate_buf: TypedBuffer<f32>,
    shared_up_buf: TypedBuffer<f32>,
}

impl MoeTestBuffers {
    fn new(
        ctx: &dyn ComputeDevice,
        hidden_size: usize,
        moe_intermediate_size: usize,
        num_experts: usize,
        top_k: usize,
    ) -> DeviceResult<Self> {
        let in_x = ctx.storage::<f32>(hidden_size)?;
        let in_logits = ctx.storage::<f32>(num_experts)?;
        let expert_bias = ctx.storage::<f32>(num_experts)?;
        let selected_indices = ctx.storage::<u32>(top_k)?;
        let selected_weights = ctx.storage::<f32>(top_k)?;
        let shared_expert_indices = ctx.storage::<u32>(1)?;
        shared_expert_indices.write(&[0u32])?;
        let expert_gate_buf = ctx.storage::<f32>(top_k * moe_intermediate_size)?;
        let expert_up_buf = ctx.storage::<f32>(top_k * moe_intermediate_size)?;
        let expert_out_buf = ctx.storage::<f32>(top_k * hidden_size)?;
        let out_y = ctx.storage::<f32>(hidden_size)?;

        let (expert_gate_w_q, expert_gate_scales, expert_gate_biases) =
            alloc_quant_buffers(ctx, num_experts * moe_intermediate_size, hidden_size)?;
        let (expert_up_w_q, expert_up_scales, expert_up_biases) =
            alloc_quant_buffers(ctx, num_experts * moe_intermediate_size, hidden_size)?;
        let (expert_down_w_q, expert_down_scales, expert_down_biases) =
            alloc_quant_buffers(ctx, num_experts * hidden_size, moe_intermediate_size)?;

        let (shared_gate_w_q, shared_gate_scales, shared_gate_biases) =
            alloc_quant_buffers(ctx, moe_intermediate_size, hidden_size)?;
        let (shared_up_w_q, shared_up_scales, shared_up_biases) =
            alloc_quant_buffers(ctx, moe_intermediate_size, hidden_size)?;
        let (shared_down_w_q, shared_down_scales, shared_down_biases) =
            alloc_quant_buffers(ctx, hidden_size, moe_intermediate_size)?;

        let shared_gate_buf = ctx.storage::<f32>(moe_intermediate_size)?;
        let shared_up_buf = ctx.storage::<f32>(moe_intermediate_size)?;

        Ok(Self {
            in_x,
            in_logits,
            expert_bias,
            selected_indices,
            selected_weights,
            shared_expert_indices,
            expert_gate_buf,
            expert_up_buf,
            expert_out_buf,
            out_y,
            expert_gate_w_q,
            expert_gate_scales,
            expert_gate_biases,
            expert_up_w_q,
            expert_up_scales,
            expert_up_biases,
            expert_down_w_q,
            expert_down_scales,
            expert_down_biases,
            shared_gate_w_q,
            shared_gate_scales,
            shared_gate_biases,
            shared_up_w_q,
            shared_up_scales,
            shared_up_biases,
            shared_down_w_q,
            shared_down_scales,
            shared_down_biases,
            shared_gate_buf,
            shared_up_buf,
        })
    }

    fn as_bindings(&self) -> MoeRecordBindings<'_> {
        MoeRecordBindings {
            in_x: &self.in_x,
            out_y: &self.out_y,
            router: MoeRouterBindings {
                in_logits: &self.in_logits,
                expert_bias: &self.expert_bias,
                selected_indices: &self.selected_indices,
                selected_weights: &self.selected_weights,
            },
            experts: MoeExpertBindings {
                gate: QuantProjBindings::separate_f32(
                    &self.expert_gate_w_q,
                    &self.expert_gate_scales,
                    &self.expert_gate_biases,
                ),
                up: QuantProjBindings::separate_f32(
                    &self.expert_up_w_q,
                    &self.expert_up_scales,
                    &self.expert_up_biases,
                ),
                down: QuantProjBindings::separate_f32(
                    &self.expert_down_w_q,
                    &self.expert_down_scales,
                    &self.expert_down_biases,
                ),
            },
            shared: MoeSharedExpertBindings {
                gate: QuantProjBindings::separate_f32(
                    &self.shared_gate_w_q,
                    &self.shared_gate_scales,
                    &self.shared_gate_biases,
                ),
                up: QuantProjBindings::separate_f32(
                    &self.shared_up_w_q,
                    &self.shared_up_scales,
                    &self.shared_up_biases,
                ),
                down: QuantProjBindings::separate_f32(
                    &self.shared_down_w_q,
                    &self.shared_down_scales,
                    &self.shared_down_biases,
                ),
                expert_indices: &self.shared_expert_indices,
            },
            scratch: MoeScratchBindings {
                expert_gate_buf: &self.expert_gate_buf,
                expert_up_buf: &self.expert_up_buf,
                expert_out_buf: &self.expert_out_buf,
                shared_gate_buf: &self.shared_gate_buf,
                shared_up_buf: &self.shared_up_buf,
            },
        }
    }
}

#[test]
fn test_moe_block_record_into_command_list_l13_3() {
    let Some((ctx, reg)) = setup_context() else {
        return;
    };

    let hidden_size = 1536;
    let moe_intermediate_size = 1408;
    let num_experts = 128;
    let top_k = 8;

    let moe = create_test_moe(hidden_size, moe_intermediate_size, num_experts);
    let bufs = MoeTestBuffers::new(
        ctx.as_ref(),
        hidden_size,
        moe_intermediate_size,
        num_experts,
        top_k,
    )
    .expect("moe test buffers");
    let bindings = bufs.as_bindings();

    let kernels = MoeKernels {
        qmv: reg.qmv_4bit.as_ref(),
        router: reg.moe_router.as_ref(),
        gather_qmv: reg.gather_qmv_4bit.as_ref(),
        swiglu_down_proj: reg.swiglu_down_proj.as_ref(),
        moe_combine: reg.moe_combine.as_ref(),
    };

    let in_x_data = vec![0.25f32; hidden_size];
    bufs.in_x.write(&in_x_data).expect("write in_x");

    let mut cmd = CommandStream::recording(Arc::clone(&ctx)).expect("command list");
    moe.record(&mut cmd, &kernels, &bindings)
        .expect("record moe block");
    cmd.submit_and_wait().expect("submit and wait moe block");

    let mut gpu_out = vec![0.0f32; hidden_size];
    bufs.out_y.read_into(&mut gpu_out).expect("read out_y");
    let mut cpu_out = vec![0.0f32; hidden_size];
    moe.forward(&in_x_data, &mut cpu_out);
    assert_rel_l2(&gpu_out, &cpu_out, TOL_CPU_GPU_F32);
}

struct MlaTestBuffers {
    in_x: TypedBuffer<f32>,
    q_down_buf: TypedBuffer<f32>,
    q_norm_buf: TypedBuffer<f32>,
    q_full_buf: TypedBuffer<f32>,
    kv_down_buf: TypedBuffer<f32>,
    kv_cache: TypedBuffer<f32>,
    kv_up_weights: TypedBuffer<f32>,
    attn_out_buf: TypedBuffer<f32>,
    gate_buf: TypedBuffer<f32>,
    out_y: TypedBuffer<f32>,
    q_down_w_q: TypedBuffer<u32>,
    q_down_scales: TypedBuffer<f32>,
    q_down_biases: TypedBuffer<f32>,
    q_down_norm_weight: TypedBuffer<f32>,
    q_up_w_q: TypedBuffer<u32>,
    q_up_scales: TypedBuffer<f32>,
    q_up_biases: TypedBuffer<f32>,
    kv_down_w_q: TypedBuffer<u32>,
    kv_down_scales: TypedBuffer<f32>,
    kv_down_biases: TypedBuffer<f32>,
    kv_down_norm_weight: TypedBuffer<f32>,
    g_w_q: TypedBuffer<u32>,
    g_scales: TypedBuffer<f32>,
    g_biases: TypedBuffer<f32>,
    dense_w_q: TypedBuffer<u32>,
    dense_scales: TypedBuffer<f32>,
    dense_biases: TypedBuffer<f32>,
}

impl MlaTestBuffers {
    fn new(
        ctx: &dyn ComputeDevice,
        hidden_size: usize,
        q_rank: usize,
        q_dim: usize,
        kv_dim: usize,
        v_dim: usize,
        num_heads: usize,
    ) -> DeviceResult<Self> {
        let in_x = ctx.storage::<f32>(hidden_size)?;
        let q_down_buf = ctx.storage::<f32>(q_rank)?;
        let q_norm_buf = ctx.storage::<f32>(q_rank)?;
        let q_full_buf = ctx.storage::<f32>(q_dim)?;
        let kv_down_buf = ctx.storage::<f32>(kv_dim)?;
        let kv_cache = ctx.storage::<f32>(TEST_SEQ_LEN * MLA_LATENT_CACHE_DIM)?;
        let kv_up_weights = ctx.storage::<f32>(4096 * 512)?;
        let attn_out_buf = ctx.storage::<f32>(v_dim)?;
        let gate_buf = ctx.storage::<f32>(num_heads)?;
        let out_y = ctx.storage::<f32>(hidden_size)?;

        let (q_down_w_q, q_down_scales, q_down_biases) =
            alloc_quant_buffers(ctx, q_rank, hidden_size)?;
        let q_down_norm_weight = ctx.storage::<f32>(q_rank)?;
        q_down_norm_weight.write(&vec![1.0f32; q_rank])?;

        let (q_up_w_q, q_up_scales, q_up_biases) = alloc_quant_buffers(ctx, q_dim, q_rank)?;
        let (kv_down_w_q, kv_down_scales, kv_down_biases) =
            alloc_quant_buffers(ctx, kv_dim, hidden_size)?;
        let kv_down_norm_weight = ctx.storage::<f32>(512)?;
        kv_down_norm_weight.write(&vec![1.0f32; 512])?;

        let (g_w_q, g_scales, g_biases) = alloc_quant_buffers(ctx, num_heads, hidden_size)?;
        let (dense_w_q, dense_scales, dense_biases) = alloc_quant_buffers(ctx, hidden_size, v_dim)?;

        Ok(Self {
            in_x,
            q_down_buf,
            q_norm_buf,
            q_full_buf,
            kv_down_buf,
            kv_cache,
            kv_up_weights,
            attn_out_buf,
            gate_buf,
            out_y,
            q_down_w_q,
            q_down_scales,
            q_down_biases,
            q_down_norm_weight,
            q_up_w_q,
            q_up_scales,
            q_up_biases,
            kv_down_w_q,
            kv_down_scales,
            kv_down_biases,
            kv_down_norm_weight,
            g_w_q,
            g_scales,
            g_biases,
            dense_w_q,
            dense_scales,
            dense_biases,
        })
    }

    fn as_bindings(&self) -> MlaRecordBindings<'_> {
        MlaRecordBindings {
            in_x: &self.in_x,
            out_y: &self.out_y,
            proj: flm_model::modules::mla::MlaProjBindings {
                q_a: QuantProjBindings::separate_f32(
                    &self.q_down_w_q,
                    &self.q_down_scales,
                    &self.q_down_biases,
                ),
                q_b: ProjBindings::base(QuantProjBindings::separate_f32(
                    &self.q_up_w_q,
                    &self.q_up_scales,
                    &self.q_up_biases,
                )),
                kv_a: QuantProjBindings::separate_f32(
                    &self.kv_down_w_q,
                    &self.kv_down_scales,
                    &self.kv_down_biases,
                ),
                dense: ProjBindings::base(QuantProjBindings::separate_f32(
                    &self.dense_w_q,
                    &self.dense_scales,
                    &self.dense_biases,
                )),
                head_gate: Some(flm_model::modules::mla::MlaHeadGateBindings {
                    proj: ProjBindings::base(QuantProjBindings::separate_f32(
                        &self.g_w_q,
                        &self.g_scales,
                        &self.g_biases,
                    )),
                    gate_buf: &self.gate_buf,
                }),
            },
            norms: flm_model::modules::mla::MlaNormBindings {
                q_a: &self.q_down_norm_weight,
                kv_a: &self.kv_down_norm_weight,
            },
            scratch: flm_model::modules::mla::MlaScratchBindings {
                q_a: &self.q_down_buf,
                q_normed: &self.q_norm_buf,
                q_full: &self.q_full_buf,
                kv_a: &self.kv_down_buf,
                attn_out: &self.attn_out_buf,
                splitk: None,
                expanded_kv: None,
            },
            kv_cache: &self.kv_cache,
            kv_b_weights: Some(&self.kv_up_weights),
            lora_scratch: None,
        }
    }
}

fn create_mla_for_test(
    hidden_size: usize,
    q_rank: usize,
    q_dim: usize,
    kv_dim: usize,
    v_dim: usize,
    num_heads: usize,
) -> MlaAttention {
    let p = flm_model::modules::mla::MlaProjections {
        q_a_proj: QuantLinear::zeros(hidden_size, q_rank),
        q_a_layernorm: RmsNorm::new(q_rank, RMS_NORM_EPS_DEFAULT, vec![1.0; q_rank]),
        q_b_proj: QuantLinear::zeros(q_rank, q_dim),
        kv_a_proj_with_mqa: QuantLinear::zeros(hidden_size, kv_dim),
        kv_a_layernorm: RmsNorm::new(512, RMS_NORM_EPS_DEFAULT, vec![1.0; 512]),
        kv_b_proj: QuantLinear::zeros(512, 4096),
        g_proj: Some(QuantLinear::zeros(hidden_size, num_heads)),
        dense: QuantLinear::zeros(v_dim, hidden_size),
    };
    MlaAttention::new(p, flm_ops::kernels::rope::ROPE_THETA).expect("valid test MLA dimensions")
}

#[test]
fn test_mla_attention_record_into_command_list_l13_3() {
    let Some((ctx, reg)) = setup_context() else {
        return;
    };

    let hidden_size = 1536;
    let q_rank = 256;
    let q_dim = 3072;
    let kv_dim = 576;
    let v_dim = 2048;
    let num_heads = 16;

    let mla = create_mla_for_test(hidden_size, q_rank, q_dim, kv_dim, v_dim, num_heads);
    let bufs = MlaTestBuffers::new(
        ctx.as_ref(),
        hidden_size,
        q_rank,
        q_dim,
        kv_dim,
        v_dim,
        num_heads,
    )
    .expect("mla test buffers");
    let bindings = bufs.as_bindings();

    let kernels = MlaRecordKernels::from(&reg);

    let in_x_data = vec![0.1f32; hidden_size];
    bufs.in_x.write(&in_x_data).expect("write in_x");

    let mut cmd = CommandStream::recording(Arc::clone(&ctx)).expect("command list");
    let params = MlaRecordParams {
        pos: TEST_POS,
        seq_len: 1,
    };
    mla.record(&mut cmd, &kernels, &bindings, params)
        .expect("record mla");
    cmd.submit_and_wait().expect("submit and wait mla");

    let mut gpu_out = vec![0.0f32; hidden_size];
    bufs.out_y.read_into(&mut gpu_out).expect("read out_y");
    let mut cpu_cache = MlaKvCache::new();
    let mut cpu_out = vec![0.0f32; hidden_size];
    mla.forward(&in_x_data, TEST_POS, &mut cpu_cache, &mut cpu_out);
    assert_rel_l2(&gpu_out, &cpu_out, TOL_CPU_GPU_F32);
    assert_eq!(cpu_cache.len(), 1);
}

fn create_kda_for_test(hidden_size: usize, proj_dim: usize, num_heads: usize) -> KdaAttention {
    let p = flm_model::modules::kda::KdaProjections {
        q_proj: QuantLinear::zeros(hidden_size, proj_dim),
        k_proj: QuantLinear::zeros(hidden_size, proj_dim),
        v_proj: QuantLinear::zeros(hidden_size, proj_dim),
        f_proj: QuantLinear::zeros(hidden_size, proj_dim),
        b_proj: QuantLinear::zeros(hidden_size, num_heads),
        g_proj: QuantLinear::zeros(hidden_size, proj_dim),
        o_proj: QuantLinear::zeros(proj_dim, hidden_size),
    };
    let w = flm_model::modules::kda::KdaCpuWeights {
        q_conv_weight: vec![0.0; proj_dim * 4],
        k_conv_weight: vec![0.0; proj_dim * 4],
        v_conv_weight: vec![0.0; proj_dim * 4],
        a_log: vec![0.0; num_heads],
        dt_bias: vec![0.0; proj_dim],
        o_norm: RmsNorm::new(128, RMS_NORM_EPS_DEFAULT, vec![1.0; 128]),
    };
    KdaAttention::new(p, w)
}

struct KdaTestBuffers {
    in_x: TypedBuffer<f32>,
    raw_q: TypedBuffer<f32>,
    raw_k: TypedBuffer<f32>,
    raw_v: TypedBuffer<f32>,
    raw_f: TypedBuffer<f32>,
    raw_b: TypedBuffer<f32>,
    raw_g: TypedBuffer<f32>,
    state_q_ring: TypedBuffer<f32>,
    state_k_ring: TypedBuffer<f32>,
    state_v_ring: TypedBuffer<f32>,
    weight_q_tap: TypedBuffer<f32>,
    weight_k_tap: TypedBuffer<f32>,
    weight_v_tap: TypedBuffer<f32>,
    filtered_q: TypedBuffer<f32>,
    filtered_k: TypedBuffer<f32>,
    filtered_v: TypedBuffer<f32>,
    decay_buf: TypedBuffer<f32>,
    beta_buf: TypedBuffer<f32>,
    dt_bias: TypedBuffer<f32>,
    a_log: TypedBuffer<f32>,
    ssm_state: TypedBuffer<f32>,
    ssm_out_buf: TypedBuffer<f32>,
    o_norm_weight: TypedBuffer<f32>,
    norm_out_buf: TypedBuffer<f32>,
    out_y: TypedBuffer<f32>,
    proj_w_q: TypedBuffer<u32>,
    proj_scales: TypedBuffer<f32>,
    proj_biases: TypedBuffer<f32>,
    b_w_q: TypedBuffer<u32>,
    b_scales: TypedBuffer<f32>,
    b_biases: TypedBuffer<f32>,
    o_w_q: TypedBuffer<u32>,
    o_scales: TypedBuffer<f32>,
    o_biases: TypedBuffer<f32>,
}

impl KdaTestBuffers {
    fn new(
        ctx: &dyn ComputeDevice,
        hidden_size: usize,
        proj_dim: usize,
        num_heads: usize,
    ) -> DeviceResult<Self> {
        let in_x = ctx.storage::<f32>(hidden_size)?;
        let raw_q = ctx.storage::<f32>(proj_dim)?;
        let raw_k = ctx.storage::<f32>(proj_dim)?;
        let raw_v = ctx.storage::<f32>(proj_dim)?;
        let raw_f = ctx.storage::<f32>(proj_dim)?;
        let raw_b = ctx.storage::<f32>(num_heads)?;
        let raw_g = ctx.storage::<f32>(proj_dim)?;

        let filtered_q = ctx.storage::<f32>(proj_dim)?;
        let filtered_k = ctx.storage::<f32>(proj_dim)?;
        let filtered_v = ctx.storage::<f32>(proj_dim)?;

        let decay_buf = ctx.storage::<f32>(proj_dim)?;
        let beta_buf = ctx.storage::<f32>(num_heads)?;
        let a_log = ctx.storage::<f32>(num_heads)?;
        let dt_bias = ctx.storage::<f32>(proj_dim)?;

        let ssm_state = ctx.storage::<f32>(num_heads * 128 * 128)?;
        let ssm_out_buf = ctx.storage::<f32>(proj_dim)?;

        let o_norm_weight = ctx.storage::<f32>(128)?;
        o_norm_weight.write(&vec![1.0f32; 128])?;
        let norm_out_buf = ctx.storage::<f32>(proj_dim)?;
        let out_y = ctx.storage::<f32>(hidden_size)?;

        let (proj_w_q, proj_scales, proj_biases) = alloc_quant_buffers(ctx, proj_dim, hidden_size)?;
        let (b_w_q, b_scales, b_biases) = alloc_quant_buffers(ctx, num_heads, hidden_size)?;
        let (o_w_q, o_scales, o_biases) = alloc_quant_buffers(ctx, hidden_size, proj_dim)?;

        Ok(Self {
            in_x,
            raw_q,
            raw_k,
            raw_v,
            raw_f,
            raw_b,
            raw_g,
            state_q_ring: ctx.storage::<f32>(3 * proj_dim)?,
            state_k_ring: ctx.storage::<f32>(3 * proj_dim)?,
            state_v_ring: ctx.storage::<f32>(3 * proj_dim)?,
            weight_q_tap: ctx.storage::<f32>(proj_dim * 4)?,
            weight_k_tap: ctx.storage::<f32>(proj_dim * 4)?,
            weight_v_tap: ctx.storage::<f32>(proj_dim * 4)?,
            filtered_q,
            filtered_k,
            filtered_v,
            decay_buf,
            beta_buf,
            dt_bias,
            a_log,
            ssm_state,
            ssm_out_buf,
            o_norm_weight,
            norm_out_buf,
            out_y,
            proj_w_q,
            proj_scales,
            proj_biases,
            b_w_q,
            b_scales,
            b_biases,
            o_w_q,
            o_scales,
            o_biases,
        })
    }

    fn as_bindings(&self) -> KdaRecordBindings<'_> {
        let proj = ProjBindings::base(QuantProjBindings::separate_f32(
            &self.proj_w_q,
            &self.proj_scales,
            &self.proj_biases,
        ));
        KdaRecordBindings {
            in_x: &self.in_x,
            out_y: &self.out_y,
            proj: KdaProjBindings {
                q: proj,
                k: proj,
                v: proj,
                f: proj,
                b: ProjBindings::base(QuantProjBindings::separate_f32(
                    &self.b_w_q,
                    &self.b_scales,
                    &self.b_biases,
                )),
                g: proj,
                o: ProjBindings::base(QuantProjBindings::separate_f32(
                    &self.o_w_q,
                    &self.o_scales,
                    &self.o_biases,
                )),
            },
            raw: KdaRawBindings {
                q: &self.raw_q,
                k: &self.raw_k,
                v: &self.raw_v,
                f: &self.raw_f,
                b: &self.raw_b,
                g: &self.raw_g,
            },
            conv: KdaConvChannels {
                q: ConvChannelBindings {
                    weight: &self.weight_q_tap,
                    state: &self.state_q_ring,
                    out: &self.filtered_q,
                },
                k: ConvChannelBindings {
                    weight: &self.weight_k_tap,
                    state: &self.state_k_ring,
                    out: &self.filtered_k,
                },
                v: ConvChannelBindings {
                    weight: &self.weight_v_tap,
                    state: &self.state_v_ring,
                    out: &self.filtered_v,
                },
            },
            gate: KdaGateBindings {
                decay: &self.decay_buf,
                beta: &self.beta_buf,
                dt_bias: &self.dt_bias,
                a_log: &self.a_log,
            },
            ssm: KdaSsmBindings {
                state: &self.ssm_state,
                out: &self.ssm_out_buf,
            },
            out_norm: KdaOutNormBindings {
                weight: &self.o_norm_weight,
                out: &self.norm_out_buf,
            },
            lora_scratch: None,
        }
    }
}

#[test]
fn test_kda_attention_record_into_command_list_l13_3() {
    let Some((ctx, reg)) = setup_context() else {
        return;
    };

    let hidden_size = 1536;
    let proj_dim = 2048;
    let num_heads = 16;
    let kda = create_kda_for_test(hidden_size, proj_dim, num_heads);
    let bufs = KdaTestBuffers::new(ctx.as_ref(), hidden_size, proj_dim, num_heads)
        .expect("kda test buffers");
    let bindings = bufs.as_bindings();

    let kernels = KdaRecordKernels::from(&reg);

    let in_x_data = vec![0.05f32; hidden_size];
    bufs.in_x.write(&in_x_data).expect("write in_x");

    let mut cmd = CommandStream::recording(Arc::clone(&ctx)).expect("command list");
    kda.record(&mut cmd, &kernels, &bindings)
        .expect("record kda");
    cmd.submit_and_wait().expect("submit and wait kda");

    let mut gpu_out = vec![0.0f32; hidden_size];
    bufs.out_y.read_into(&mut gpu_out).expect("read out_y");
    let mut conv_q = KdaConvState::new();
    let mut conv_k = KdaConvState::new();
    let mut conv_v = KdaConvState::new();
    let mut ssm = KdaRecurrentState::new();
    let mut cpu_out = vec![0.0f32; hidden_size];
    kda.forward(
        &in_x_data,
        &mut conv_q,
        &mut conv_k,
        &mut conv_v,
        &mut ssm,
        &mut cpu_out,
    );
    assert_rel_l2(&gpu_out, &cpu_out, TOL_CPU_GPU_F32);
}

#[test]
fn test_gpu_tensor_state_allocations_l13_4() {
    let Some((ctx, _reg)) = setup_context() else {
        return;
    };

    // 1. MLA KV cache GpuTensor allocation (576 floats per token)
    let mut mla_cache = MlaKvCache::new();
    mla_cache
        .allocate_device_tensor(Arc::clone(&ctx), TEST_SEQ_LEN)
        .expect("mla allocate_device_tensor");
    let tensor = mla_cache.device_tensor().expect("mla device tensor");
    assert_eq!(
        tensor.shape.as_slice(),
        &[TEST_SEQ_LEN, MLA_LATENT_CACHE_DIM]
    );
    assert_eq!(tensor.numel(), TEST_SEQ_LEN * MLA_LATENT_CACHE_DIM);

    // 2. KDA Conv State GpuTensor allocation [3, 2048]
    let mut conv = KdaConvState::new();
    conv.allocate_device_tensor(Arc::clone(&ctx))
        .expect("conv allocate_device_tensor");
    let conv_tensor = conv.device_tensor().expect("conv device tensor");
    assert_eq!(
        conv_tensor.shape.as_slice(),
        &[KDA_CONV_STATE_FRAMES, KDA_PROJ_DIM]
    );

    // 3. KDA Recurrent State GpuTensor allocation [16, 128, 128]
    let mut ssm = KdaRecurrentState::new();
    ssm.allocate_device_tensor(Arc::clone(&ctx))
        .expect("ssm allocate_device_tensor");
    let ssm_tensor = ssm.device_tensor().expect("ssm device tensor");
    assert_eq!(
        ssm_tensor.shape.as_slice(),
        &[NUM_ATTENTION_HEADS, KDA_HEAD_DIM, KDA_HEAD_DIM]
    );

    // 4. ModelState whole-model GpuTensor allocation
    let plans = vec![
        LayerPlan {
            layer_idx: LayerIdx(0),
            attention: AttentionKind::Mla,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        },
        LayerPlan {
            layer_idx: LayerIdx(1),
            attention: AttentionKind::Kda,
            attn_cfg: CfgIdx::new(1),
            mlp: MlpKind::Moe,
            mlp_cfg: CfgIdx::new(1),
        },
    ];
    let mut model_state = ModelState::from_plans(&plans);
    model_state
        .allocate_device_tensor(&ctx, TEST_SEQ_LEN)
        .expect("allocate_device_tensor for model state");

    match &model_state.layers[0] {
        LayerState::Mla(cache) => {
            let t = cache.device_tensor().expect("mla tensor");
            assert_eq!(t.shape.as_slice(), &[TEST_SEQ_LEN, MLA_LATENT_CACHE_DIM]);
        }
        _ => panic!("Expected MLA layer"),
    }

    match &model_state.layers[1] {
        LayerState::Kda {
            conv_q,
            conv_k,
            conv_v,
            ssm,
        } => {
            assert!(conv_q.device_tensor().is_some());
            assert!(conv_k.device_tensor().is_some());
            assert!(conv_v.device_tensor().is_some());
            assert!(ssm.device_tensor().is_some());
        }
        _ => panic!("Expected KDA layer"),
    }
}

#[test]
fn test_mla_release_host_shadow_frees_sealed_pages_and_readback_restores_them() {
    const TOKENS: usize = 131;
    let ctx: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let mut cache = MlaKvCache::new();
    cache
        .allocate_device(ctx.as_ref(), TOKENS)
        .expect("allocate device buffer");
    for token in 0..TOKENS {
        let value = f32::from(u16::try_from(token).expect("token index fits u16"));
        cache.push(
            &[value + 0.5; MLA_KV_LORA_RANK],
            &[-value; MLA_QK_ROPE_HEAD_DIM],
        );
    }
    cache.sync_from_device(TOKENS).expect("initial readback");
    assert_eq!(cache.prefix_pages().len(), 2, "two full pages sealed");
    let before: Vec<(Vec<f32>, Vec<f32>)> = cache
        .entries
        .iter()
        .map(|e| (e.latent.clone(), e.k_pe.clone()))
        .collect();
    assert!(!cache.has_unbacked_device_tokens(TOKENS));

    cache.release_host_shadow();

    assert!(cache.prefix_pages().is_empty(), "sealed pages are freed");
    assert!(cache.tail_entries().is_empty());
    assert!(
        cache
            .entries
            .iter()
            .all(|e| e.latent.is_empty() && e.k_pe.is_empty())
    );
    assert_eq!(cache.host_sealed_entry_float_allocations(), 0);
    assert!(
        cache.has_unbacked_device_tokens(TOKENS),
        "the device buffer is the only copy, so host export must read it back"
    );

    cache
        .sync_from_device(TOKENS)
        .expect("readback after release");
    let after: Vec<(Vec<f32>, Vec<f32>)> = cache
        .entries
        .iter()
        .map(|e| (e.latent.clone(), e.k_pe.clone()))
        .collect();
    assert_eq!(after, before, "device readback restores identical KV");
    assert_eq!(cache.prefix_pages().len(), 2);
    assert!(!cache.has_unbacked_device_tokens(TOKENS));
}
