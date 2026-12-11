// verification-level: V2
//! Verification of mobile `maxStorageBufferRange`-safe expert-banked MoE GPU dispatch (`Affine4`
//! and native GGUF `K-quant`, `DeepSeek` sigmoid group top-k + Qwen softmax top-k + shared experts)
//! and GPU worker optimizations (`GpuLayerRangeResources` Split-K MLA + wide dense arena sizing,
//! zero host KV shadow retention, and single end-of-batch KDA prefill snapshot with exact `K = 4`
//! speculative mid-batch rollback).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use flm_common::{Error, GenerationConfig, LayerIdx, Result, WeightScheme};
use flm_engine::{
    Engine,
    device::{
        DevicePlacementPlan, DevicePreference, LayerRange, LayerRangeExecutor, LayerRangePipeline,
        LocalLayerRangeExecutor, RemoteLayerRangeRequest, SplitMode,
        layer_range::RangeModelState,
        layer_range_gpu::{GpuLayerRangeResources, MAX_SPECULATIVE_KDA_SNAPSHOT_BATCH},
        select_compute_device,
    },
    gpu_decode_state::GpuDecodeState,
    sampling::sample_greedy,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    loader::load_model_from_gguf_store,
    model::{
        AttentionModule, DecoderLayer, LayerState, MlpModule, Model,
        graph_weights::{
            MlpWeights, MoeWeights, TensorRole, WeightRef, quant::compute_stacked_experts_per_bank,
        },
        record::{ForwardParams, ScratchRegionPool},
    },
    modules::{
        linear::QuantLinear,
        moe::{
            MoeBlock, MoeExpertBindings, MoeKernels, MoeRecordBindings, MoeRouterBindings,
            MoeScratchBindings, MoeSharedExpertBindings, RouterParams, RouterScratch,
        },
        norm::RmsNorm,
    },
};
use flm_ops::{
    CpuDevice, KernelRegistry,
    kernels::{
        encode_q4_k_blocks, encode_q5_k_blocks, encode_q6_k_blocks,
        moe_kquant::{ID_GATHER_QMV_KQUANT, ID_SWIGLU_DOWN_KQUANT},
        qgemm::{
            ID_GATHER_QMV_4BIT, ID_GATHER_QMV_4BIT_MR16, ID_SWIGLU_DOWN_PROJ,
            ID_SWIGLU_DOWN_PROJ_MR16,
        },
    },
};
use flm_quant::{BlockQ4_K, BlockQ5_K, BlockQ6_K, QK_K};
use flm_safetensors::{
    GgufMappedStore, GgufMetadataValue as MV, GgufTensorType as GT, build_gguf_v3_bytes,
};
use gpu_compute::{
    BackendKind, BufferDesc, BufferRef, CommandRecorder, CommandStream, ComputeDevice,
    ComputeKernel, DeviceBuffer, DeviceCaps, DeviceError, Dispatch, KernelSpec, ReadbackTicket,
    Stage, Submission, TypedBuffer,
};

type DevRes<T> = std::result::Result<T, DeviceError>;

const MALI_G710_MAX_SSBO_BYTES: u64 = 256 * 1024 * 1024;
const WEBGPU_MIN_SSBO_BYTES: u64 = 128 * 1024 * 1024;
const MOBILE_OFFSET_ALIGN_BYTES: u64 = 256;
const NUM_EXPERTS: usize = 16;
const TOP_K: usize = 4;
const LEGACY_SMALL_ARENA_WORDS: usize = 256 * 1024;
const GGUF_ALIGN_BYTES: usize = 32;
const GPU_UNBANKED_MAX_ABS_TOL: f32 = 1e-5;
const AFFINE4_CPU_MAX_REL_L2_TOL: f64 = 2.5e-2;
const KQUANT_CPU_MAX_REL_L2_TOL: f64 = 3.0e-2;

/// Probes steering exclusively into bank 0, bank 1, bank 2, bank 3, scrambled across all 4 banks
/// simultaneously, boundary experts + ragged 1-expert tail bank (`15`), and reversed interiors.
const FOUR_BANK_PROBES: [[usize; TOP_K]; 7] = [
    [0, 1, 2, 3],
    [4, 5, 6, 7],
    [8, 9, 10, 11],
    [12, 13, 14, 15],
    [14, 2, 9, 5],
    [15, 0, 7, 8],
    [11, 3, 13, 6],
];

const DEEPSEEK_2L_JSON: &str = r#"{"model_type":"deepseek_v3","hidden_size":128,"intermediate_size":256,"moe_intermediate_size":128,"num_hidden_layers":2,"first_k_dense_replace":1,"num_attention_heads":4,"num_key_value_heads":4,"kv_lora_rank":64,"q_lora_rank":64,"qk_nope_head_dim":16,"qk_rope_head_dim":16,"v_head_dim":16,"n_routed_experts":16,"n_shared_experts":1,"num_experts_per_tok":4,"n_group":8,"topk_group":4,"routed_scaling_factor":2.5,"norm_topk_prob":true,"vocab_size":64,"max_position_embeddings":128}"#;
const QWEN_MOE_2L_JSON: &str = r#"{"architectures":["Qwen3_5MoeForConditionalGeneration"],"model_type":"qwen3_5_moe","hidden_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":32,"linear_key_head_dim":32,"linear_value_head_dim":32,"linear_num_key_heads":4,"linear_num_value_heads":4,"linear_conv_kernel_dim":4,"full_attention_interval":2,"attn_output_gate":true,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,"num_experts":16,"num_experts_per_tok":4,"vocab_size":64,"max_position_embeddings":128,"rope_theta":10000000.0,"rms_norm_eps":1e-6}"#;
const DEEPSEEK_4L_JSON: &str = r#"{"model_type":"deepseek_v3","hidden_size":128,"intermediate_size":256,"moe_intermediate_size":64,"num_hidden_layers":4,"first_k_dense_replace":1,"num_attention_heads":8,"num_key_value_heads":8,"kv_lora_rank":64,"q_lora_rank":64,"qk_nope_head_dim":16,"qk_rope_head_dim":16,"v_head_dim":16,"n_routed_experts":16,"n_shared_experts":1,"num_experts_per_tok":4,"n_group":8,"topk_group":4,"routed_scaling_factor":2.5,"norm_topk_prob":true,"vocab_size":64,"max_position_embeddings":128}"#;
const QWEN_HYBRID_4L_JSON: &str = r#"{"architectures":["Qwen3_5MoeForConditionalGeneration"],"model_type":"qwen3_5_moe","hidden_size":128,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"linear_key_head_dim":32,"linear_value_head_dim":32,"linear_num_key_heads":4,"linear_num_value_heads":4,"linear_conv_kernel_dim":4,"full_attention_interval":4,"attn_output_gate":true,"moe_intermediate_size":64,"shared_expert_intermediate_size":64,"num_experts":16,"num_experts_per_tok":4,"vocab_size":64,"max_position_embeddings":128,"rope_theta":10000000.0,"rms_norm_eps":1e-6}"#;

fn compute_err<E: std::fmt::Display>(err: E) -> Error {
    Error::Compute(err.to_string())
}

#[derive(Debug, Default)]
struct SsboDispatchStats {
    gather_dispatches: AtomicU64,
    down_dispatches: AtomicU64,
    max_moe_binding: AtomicU64,
    max_any_binding: AtomicU64,
}

impl SsboDispatchStats {
    fn reset(&self) {
        self.gather_dispatches.store(0, Ordering::Relaxed);
        self.down_dispatches.store(0, Ordering::Relaxed);
        self.max_moe_binding.store(0, Ordering::Relaxed);
        self.max_any_binding.store(0, Ordering::Relaxed);
    }

    fn snapshot(&self) -> (u64, u64, u64) {
        (
            self.gather_dispatches.load(Ordering::Relaxed),
            self.down_dispatches.load(Ordering::Relaxed),
            self.max_moe_binding.load(Ordering::Relaxed),
        )
    }
}

#[derive(Debug)]
struct MobileSsboCapRecorder {
    inner: Box<dyn CommandRecorder>,
    ssbo_cap: u64,
    align: u64,
    enforce_all: bool,
    stats: Arc<SsboDispatchStats>,
}

impl MobileSsboCapRecorder {
    fn validate(&self, kernel: &dyn ComputeKernel, bindings: &[BufferRef<'_>]) -> DevRes<()> {
        let kid = kernel.id().as_str();
        let is_g = kid == ID_GATHER_QMV_4BIT.as_str()
            || kid == ID_GATHER_QMV_4BIT_MR16.as_str()
            || kid == ID_GATHER_QMV_KQUANT.as_str();
        let is_d = kid == ID_SWIGLU_DOWN_PROJ.as_str()
            || kid == ID_SWIGLU_DOWN_PROJ_MR16.as_str()
            || kid == ID_SWIGLU_DOWN_KQUANT.as_str();
        if is_g {
            self.stats.gather_dispatches.fetch_add(1, Ordering::Relaxed);
        }
        if is_d {
            self.stats.down_dispatches.fetch_add(1, Ordering::Relaxed);
        }
        for (slot, b) in bindings.iter().enumerate() {
            if !b.offset_bytes.is_multiple_of(self.align) {
                return Err(DeviceError::UnalignedOffset {
                    offset: b.offset_bytes,
                    required_alignment: self.align,
                });
            }
            self.stats
                .max_any_binding
                .fetch_max(b.len_bytes, Ordering::Relaxed);
            let moe_w = (is_g && (slot == 2 || (slot == 3 && bindings.len() >= 5)))
                || (is_d && (slot == 3 || (slot == 4 && bindings.len() >= 6)));
            if moe_w {
                self.stats
                    .max_moe_binding
                    .fetch_max(b.len_bytes, Ordering::Relaxed);
            }
            if (self.enforce_all || moe_w) && b.len_bytes > self.ssbo_cap {
                return Err(DeviceError::Backend {
                    message: format!("{kid}[{slot}] len {} > cap {}", b.len_bytes, self.ssbo_cap),
                });
            }
        }
        Ok(())
    }
}

impl CommandRecorder for MobileSsboCapRecorder {
    fn dispatch(
        &mut self,
        k: &dyn ComputeKernel,
        g: Dispatch,
        b: &[BufferRef<'_>],
        p: &[u8],
    ) -> DevRes<()> {
        self.validate(k, b)?;
        self.inner.dispatch(k, g, b, p)
    }

    fn dispatch_indirect(
        &mut self,
        k: &dyn ComputeKernel,
        b: &[BufferRef<'_>],
        p: &[u8],
        i: BufferRef<'_>,
    ) -> DevRes<()> {
        self.validate(k, b)?;
        self.inner.dispatch_indirect(k, b, p, i)
    }

    fn barrier(&mut self, src: Stage, dst: Stage) -> DevRes<()> {
        self.inner.barrier(src, dst)
    }

    fn copy(&mut self, src: BufferRef<'_>, dst: BufferRef<'_>) -> DevRes<()> {
        self.inner.copy(src, dst)
    }

    fn timestamp(&mut self, label: &str) -> DevRes<u32> {
        self.inner.timestamp(label)
    }

    fn submit(self: Box<Self>) -> DevRes<Box<dyn Submission>> {
        self.inner.submit()
    }
}

#[derive(Debug)]
struct MobileSsboCapDevice {
    inner: Arc<dyn ComputeDevice>,
    caps: DeviceCaps,
    enforce_all: bool,
    enforce_alloc: bool,
    stats: Arc<SsboDispatchStats>,
}

impl MobileSsboCapDevice {
    fn wrap(
        inner: Arc<dyn ComputeDevice>,
        ssbo_cap: u64,
        buf_cap: Option<u64>,
        enforce_all: bool,
    ) -> Arc<Self> {
        let mut caps = inner.caps().clone();
        caps.max_storage_buffer_range = ssbo_cap;
        caps.min_storage_buffer_offset_alignment = caps
            .min_storage_buffer_offset_alignment
            .max(MOBILE_OFFSET_ALIGN_BYTES);
        if let Some(bc) = buf_cap {
            caps.max_buffer_size = bc;
        }
        Arc::new(Self {
            inner,
            caps,
            enforce_all,
            enforce_alloc: buf_cap.is_some(),
            stats: Arc::new(SsboDispatchStats::default()),
        })
    }
}

impl ComputeDevice for MobileSsboCapDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn backend_kind(&self) -> BackendKind {
        self.inner.backend_kind()
    }
    fn supports_spirv(&self) -> bool {
        self.inner.supports_spirv()
    }
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    fn alloc(&self, desc: &BufferDesc) -> DevRes<Arc<dyn DeviceBuffer>> {
        if self.enforce_alloc && desc.size_bytes > self.caps.max_buffer_size {
            return Err(DeviceError::AllocationFailed {
                size_bytes: desc.size_bytes,
                reason: "exceeds capped max_buffer_size".to_owned(),
            });
        }
        self.inner.alloc(desc)
    }

    fn compile(&self, spec: &KernelSpec<'_>) -> DevRes<Arc<dyn ComputeKernel>> {
        self.inner.compile(spec)
    }

    fn recorder(&self) -> DevRes<Box<dyn CommandRecorder>> {
        Ok(Box::new(MobileSsboCapRecorder {
            inner: self.inner.recorder()?,
            ssbo_cap: self.caps.max_storage_buffer_range,
            align: self.caps.min_storage_buffer_offset_alignment,
            enforce_all: self.enforce_all,
            stats: Arc::clone(&self.stats),
        }))
    }

    fn enqueue_read(&self, b: &dyn DeviceBuffer, off: usize, len: usize) -> DevRes<ReadbackTicket> {
        self.inner.enqueue_read(b, off, len)
    }

    fn poll_read(&self, ticket: ReadbackTicket) -> DevRes<Option<Vec<u8>>> {
        self.inner.poll_read(ticket)
    }

    fn wait_read(&self, ticket: ReadbackTicket) -> DevRes<Vec<u8>> {
        self.inner.wait_read(ticket)
    }
}

fn select_real_gpu() -> Result<Arc<dyn ComputeDevice>> {
    let dev = select_compute_device(DevicePreference::Vulkan)
        .or_else(|_e| select_compute_device(DevicePreference::Wgpu))?;
    assert!(
        !dev.as_any().is::<CpuDevice>(),
        "expected Vulkan or WebGPU device"
    );
    Ok(dev)
}

fn rel_l2_and_max_abs(actual: &[f32], expected: &[f32]) -> (f64, f32) {
    assert_eq!(actual.len(), expected.len());
    let (mut sq_err, mut sq_ref, mut max_abs) = (0.0_f64, 0.0_f64, 0.0_f32);
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(
            a.is_finite() && b.is_finite(),
            "non-finite value: {a} vs {b}"
        );
        max_abs = max_abs.max((a - b).abs());
        let d = f64::from(a) - f64::from(b);
        sq_err += d * d;
        sq_ref += f64::from(b) * f64::from(b);
    }
    (
        if sq_ref > 0.0 {
            (sq_err / sq_ref).sqrt()
        } else {
            sq_err.sqrt()
        },
        max_abs,
    )
}

fn assert_batch_parity(
    label: &str,
    banked: &[Vec<f32>],
    unbanked: &[Vec<f32>],
    cpu: &[Vec<f32>],
    cpu_tol: f64,
) {
    for (idx, ((b, u), c)) in banked.iter().zip(unbanked).zip(cpu).enumerate() {
        let gpu_abs = rel_l2_and_max_abs(b, u).1;
        assert!(
            gpu_abs <= GPU_UNBANKED_MAX_ABS_TOL,
            "{label}[{idx}] GPU diff={gpu_abs}"
        );
        let cpu_rel = rel_l2_and_max_abs(b, c).0;
        assert!(
            cpu_rel <= cpu_tol,
            "{label}[{idx}] CPU rel_l2={cpu_rel} > {cpu_tol}"
        );
    }
}

fn f32_kv_policy(model: &Arc<Model>) -> Result<flm_common::policy::ExecutionPolicy> {
    let tok: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(flm_tokenizer::BpeTokenizer::dummy());
    let mut policy = Engine::new(Arc::clone(model), tok, GenerationConfig::default())?.policy;
    policy.quant.kv = flm_common::KvPrecision::F32;
    Ok(policy)
}

fn small_f32(val: usize) -> f32 {
    f32::from(u8::try_from(val).expect("small bounded test index fits in u8"))
}

fn install_bank_steering_router(moe: &mut MoeBlock) {
    let h = moe.hidden_size;
    moe.gate_weight.fill(0.0);
    for exp in 0..moe.num_experts {
        moe.gate_weight[exp * h + (exp % h)] = 14.0;
        if let Some(b) = moe.expert_bias.get_mut(exp) {
            *b = 0.01 + small_f32(exp) * 0.003;
        }
    }
}

fn make_probes(hidden: usize, salt_base: usize) -> Vec<Vec<f32>> {
    FOUR_BANK_PROBES
        .iter()
        .enumerate()
        .map(|(p_idx, targets)| {
            let salt = p_idx + salt_base;
            let mut x: Vec<f32> = (0..hidden)
                .map(|i| {
                    if i < NUM_EXPERTS {
                        -1.2
                    } else {
                        (small_f32((i * 7 + salt * 13) % 19) - 9.0) * 0.02
                    }
                })
                .collect();
            for (rank, &exp) in targets.iter().enumerate() {
                x[exp % hidden] = 2.8 - small_f32(rank) * 0.25;
            }
            x
        })
        .collect()
}

fn clone_model_to_device(src: &Model, dev: Arc<dyn ComputeDevice>) -> Model {
    Model::new(
        dev,
        src.config.clone(),
        src.plans.clone(),
        src.word_embeddings.clone(),
        src.layers.clone(),
        src.norm.clone(),
        src.lm_head.clone(),
    )
}

fn moe_weights_at(model: &Model, layer_idx: usize) -> Result<MoeWeights> {
    let gw = model.ensure_graph_weights()?;
    let MlpWeights::Moe(mw) = &gw.layer(LayerIdx::new(layer_idx))?.mlp else {
        return Err(Error::Config(format!(
            "layer {layer_idx} expected MoeWeights"
        )));
    };
    Ok((**mw).clone())
}

fn run_single_moe_layer_gpu(
    model: &Model,
    layer_idx: usize,
    inputs: &[Vec<f32>],
) -> Result<Vec<Vec<f32>>> {
    let (weights, kernels) = (model.ensure_graph_weights()?, model.ensure_kernels()?);
    let mut state = model.create_state();
    let ctx = model.context.as_ref();
    state.ensure_device_capacity(
        ctx,
        inputs.len().max(1),
        0,
        model.config.max_position_embeddings.max(64),
    )?;
    let h_buf = TypedBuffer::<f32>::storage(ctx, model.config.hidden_size).map_err(compute_err)?;
    let arena =
        TypedBuffer::<u32>::storage(ctx, GpuDecodeState::required_arena_words_for_model(model))
            .map_err(compute_err)?;
    let dummy_logits = TypedBuffer::<f32>::storage(ctx, 1).map_err(compute_err)?;
    let pool = ScratchRegionPool::new();
    let mut outs = Vec::with_capacity(inputs.len());
    for x in inputs {
        h_buf.write(x).map_err(compute_err)?;
        let params = ForwardParams {
            kernels: &kernels,
            weights: &weights,
            state: &mut state,
            h_buf: &h_buf,
            arena: &arena,
            region_pool: Some(&pool),
            out_logits: &dummy_logits,
            hidden_clip: None,
            clip_counter_buf: None,
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };
        let mut cmd = CommandStream::recording(Arc::clone(&model.context)).map_err(compute_err)?;
        model.record_layer_range(&mut cmd, &params, layer_idx, layer_idx + 1)?;
        cmd.submit_and_wait().map_err(compute_err)?;
        let mut y = vec![0.0_f32; model.config.hidden_size];
        h_buf.read_into(&mut y).map_err(compute_err)?;
        for ls in &mut state.layers {
            match ls {
                LayerState::Gqa(c) => c.advance(),
                LayerState::Mla(c) => c.advance(),
                LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
            }
        }
        outs.push(y);
    }
    Ok(outs)
}

fn run_single_moe_layer_cpu(
    model: &Model,
    layer_idx: usize,
    inputs: &[Vec<f32>],
) -> Result<Vec<Vec<f32>>> {
    let mut state = model.create_state();
    let mut scratch = flm_engine::device::layer_range::LayerScratch::default();
    inputs
        .iter()
        .map(|x| {
            let mut h = x.clone();
            flm_engine::device::layer_range::forward_layer_tokens(
                model,
                layer_idx,
                &mut state,
                &mut h,
                1,
                &mut scratch,
            )?;
            Ok(h)
        })
        .collect()
}

fn assert_routed_coverage_across_4_banks(moe: &MoeBlock, probes: &[Vec<f32>]) {
    let mut seen_banks = [false; 4];
    let mut r_scratch = RouterScratch::for_dims(moe.num_experts, moe.n_group.max(1), moe.top_k);
    for (p_idx, x) in probes.iter().enumerate() {
        let logits: Vec<f32> = moe
            .gate_weight
            .chunks_exact(moe.hidden_size)
            .map(|row| row.iter().zip(x).map(|(w, v)| w * v).sum())
            .collect();
        let (mut sel, mut wts) = (vec![0usize; moe.top_k], vec![0.0_f32; moe.top_k]);
        if moe.is_softmax_routing {
            MoeBlock::select_experts_softmax_with_norm_topk_scratch(
                &logits,
                moe.top_k,
                moe.norm_topk,
                moe.routed_scaling,
                &mut sel,
                &mut wts,
                &mut r_scratch,
            );
        } else {
            let rp = RouterParams {
                top_k: moe.top_k,
                n_group: moe.n_group.max(1),
                topk_group: moe.topk_group.max(1),
                routed_scaling: moe.routed_scaling,
            };
            MoeBlock::select_experts_with_norm_topk_scratch(
                &logits,
                Some(&moe.expert_bias),
                rp,
                moe.norm_topk,
                &mut sel,
                &mut wts,
                &mut r_scratch,
            );
        }
        for &exp in &sel {
            seen_banks[exp.div_euclid(4)] = true;
            if p_idx < 4 {
                assert_eq!(
                    exp.div_euclid(4),
                    p_idx,
                    "probe {p_idx} expected bank {p_idx}, got {sel:?}"
                );
            }
        }
    }
    assert_eq!(
        seen_banks, [true; 4],
        "probes must cover banks 0, 1, 2, and 3"
    );
}

#[test]
fn test_mobile_hardware_ssbo_bank_partition_geometry() -> Result<()> {
    let what = WeightRef::layer(LayerIdx::new(3), TensorRole::MoeExpertsGateProj);
    // DeepSeek-V3 671B (256 experts, 7168x2048 -> 7 MiB/exp): 36/bank -> 8 banks <= 256 MiB Mali cap
    let ds_per =
        compute_stacked_experts_per_bank(MALI_G710_MAX_SSBO_BYTES, 7 * 1024 * 1024, 256, what)?;
    assert_eq!((ds_per, 256_usize.div_ceil(ds_per)), (36, 8));
    // Qwen3.5-397B (512 experts, 4096x1024 -> 2 MiB/exp): 128/bank -> 4 exact 256 MiB banks
    let q397_per =
        compute_stacked_experts_per_bank(MALI_G710_MAX_SSBO_BYTES, 2 * 1024 * 1024, 512, what)?;
    assert_eq!((q397_per, 512_usize.div_ceil(q397_per)), (128, 4));
    // Qwen3-Next 80B (512 experts, 2048x512): 1 bank Affine4 on Mali 256 MiB, 2 banks on WebGPU 128 MiB & Q4_K Mali
    assert_eq!(
        compute_stacked_experts_per_bank(MALI_G710_MAX_SSBO_BYTES, 512 * 1024, 512, what)?,
        512
    );
    assert_eq!(
        compute_stacked_experts_per_bank(WEBGPU_MIN_SSBO_BYTES, 512 * 1024, 512, what)?,
        256
    );
    let q80_kq = compute_stacked_experts_per_bank(
        MALI_G710_MAX_SSBO_BYTES,
        (2048 * 512_usize).div_euclid(QK_K) * 144,
        512,
        what,
    )?;
    assert_eq!((q80_kq, 512_usize.div_ceil(q80_kq)), (455, 2));
    Ok(())
}

#[test]
fn test_banked_affine4_moe_deepseek_sigmoid_and_qwen_softmax_parity() -> Result<()> {
    const SINGLE_WQ: u64 = (128_u64 * 128).div_euclid(8) * 4; // 8,192 B/expert
    const FOUR_BANK_CAP: u64 = 4 * SINGLE_WQ; // 32,768 B -> 4 banks [0..4, 4..8, 8..12, 12..16]
    const RAGGED_CAP: u64 = 3 * SINGLE_WQ; // 24,576 B -> 6 banks [3, 3, 3, 3, 3, 1]

    let real_gpu = select_real_gpu()?;
    let probes = make_probes(128, 1);
    let n_probes = probes.len() as u64;

    for (name, cfg_json, is_qwen, seed) in [
        (
            "deepseek_sigmoid_group_topk",
            DEEPSEEK_2L_JSON,
            false,
            0xD1_516A_u64,
        ),
        (
            "qwen_softmax_topk_shared_gate",
            QWEN_MOE_2L_JSON,
            true,
            0xD1_50F7_u64,
        ),
    ] {
        let cfg = ModelConfig::from_json_str(cfg_json)?;
        let mut base = build_seeded_random_model(Arc::clone(&real_gpu), &cfg, seed);
        {
            let Some(MlpModule::Moe(moe)) = base.layers.get_mut(1).map(|l| &mut l.mlp) else {
                return Err(Error::Config(format!("{name}: layer 1 must be MoE")));
            };
            assert_eq!(
                (moe.is_softmax_routing, moe.shared_expert_gate.is_some()),
                (is_qwen, is_qwen)
            );
            assert_eq!(moe.shared_gate_proj.out_features, 128);
            install_bank_steering_router(moe);
            assert_routed_coverage_across_4_banks(moe, &probes);
        }

        // 1. Unbanked fast path: 1 bank, 1 gather dispatch per gate/up, 1 down dispatch per token.
        let u_dev =
            MobileSsboCapDevice::wrap(Arc::clone(&real_gpu), MALI_G710_MAX_SSBO_BYTES, None, false);
        let u_model = clone_model_to_device(&base, u_dev.clone());
        let u_mw = moe_weights_at(&u_model, 1)?;
        assert!(!u_mw.is_expert_banked() && u_mw.max_expert_bank_count() == 1);
        u_dev.stats.reset();
        let ref_gpu = run_single_moe_layer_gpu(&u_model, 1, &probes)?;
        assert_eq!(
            (u_dev.stats.snapshot().0, u_dev.stats.snapshot().1),
            (2 * n_probes, n_probes)
        );
        let cpu_oracle = run_single_moe_layer_cpu(&base, 1, &probes)?;

        // 2. 4-bank zero-offset GPU forward across banks 0, 1, 2, and 3.
        let b4_dev = MobileSsboCapDevice::wrap(Arc::clone(&real_gpu), FOUR_BANK_CAP, None, false);
        let b4_model = clone_model_to_device(&base, b4_dev.clone());
        let b4_mw = moe_weights_at(&b4_model, 1)?;
        assert_eq!(b4_mw.experts_gate.expert_bank_count(), 4);
        assert_eq!(b4_mw.experts_up.expert_bank_count(), 4);
        assert_eq!(b4_mw.experts_down.expert_bank_count(), 4);
        assert_eq!(b4_mw.max_routed_binding_bytes(), FOUR_BANK_CAP);
        assert_eq!(b4_mw.device_bytes(), u_mw.device_bytes());
        b4_dev.stats.reset();
        let b4_outs = run_single_moe_layer_gpu(&b4_model, 1, &probes)?;
        let (g_cnt, d_cnt, max_b) = b4_dev.stats.snapshot();
        assert_eq!((g_cnt, d_cnt), (8 * n_probes, 4 * n_probes));
        assert!(max_b <= FOUR_BANK_CAP);
        assert_batch_parity(
            name,
            &b4_outs,
            &ref_gpu,
            &cpu_oracle,
            AFFINE4_CPU_MAX_REL_L2_TOL,
        );

        // 3. Ragged 6-bank ([3,3,3,3,3,1]) exercising 1-expert tail bank #5 (expert 15).
        let r_dev = MobileSsboCapDevice::wrap(Arc::clone(&real_gpu), RAGGED_CAP, None, false);
        let r_model = clone_model_to_device(&base, r_dev);
        let r_mw = moe_weights_at(&r_model, 1)?;
        assert!(r_mw.max_expert_bank_count() == 6 && r_mw.max_routed_binding_bytes() <= RAGGED_CAP);
        let r_outs = run_single_moe_layer_gpu(&r_model, 1, &probes)?;
        assert_batch_parity(
            name,
            &r_outs,
            &ref_gpu,
            &cpu_oracle,
            AFFINE4_CPU_MAX_REL_L2_TOL,
        );

        // 4. Verify max_buffer_size cap on upload + standalone BindingSlice sub-window fallback.
        if is_qwen {
            let mb_dev = MobileSsboCapDevice::wrap(
                Arc::clone(&real_gpu),
                MALI_G710_MAX_SSBO_BYTES,
                Some(8 * SINGLE_WQ),
                false,
            );
            let mb_mw = moe_weights_at(&clone_model_to_device(&base, mb_dev), 1)?;
            assert_eq!(
                (
                    mb_mw.max_expert_bank_count(),
                    mb_mw.max_routed_binding_bytes()
                ),
                (2, 8 * SINGLE_WQ)
            );
            assert_standalone_sub_buffer_parity(
                &real_gpu,
                &base,
                &u_mw,
                &probes[4],
                FOUR_BANK_CAP,
            )?;
        }
    }
    Ok(())
}

fn assert_standalone_sub_buffer_parity(
    real_gpu: &Arc<dyn ComputeDevice>,
    base_model: &Model,
    u_mw: &MoeWeights,
    probe: &[f32],
    cap_bytes: u64,
) -> Result<()> {
    let Some(MlpModule::Moe(moe)) = base_model.layers.get(1).map(|l| &l.mlp) else {
        return Err(Error::Config("expected MoE on layer 1".to_owned()));
    };
    let s_dev = MobileSsboCapDevice::wrap(Arc::clone(real_gpu), cap_bytes, None, true);
    let s_dyn: Arc<dyn ComputeDevice> = s_dev.clone();
    let ctx = s_dyn.as_ref();
    let (h, inter) = (moe.hidden_size, moe.moe_intermediate_size);
    let fbuf = |n| TypedBuffer::<f32>::storage(ctx, n).map_err(compute_err);
    let in_x = TypedBuffer::<f32>::storage_from(ctx, probe).map_err(compute_err)?;
    let sel_idx = TypedBuffer::<u32>::storage_from(ctx, &[14, 2, 9, 5]).map_err(compute_err)?;
    let zero_idx = TypedBuffer::<u32>::storage_from(ctx, &[0]).map_err(compute_err)?;
    let sel_w =
        TypedBuffer::<f32>::storage_from(ctx, &[0.4, 0.3, 0.2, 0.1]).map_err(compute_err)?;
    let (out_y, dummy_l, eo) = (fbuf(h)?, fbuf(moe.num_experts)?, fbuf(TOP_K * h)?);
    let (eg, eu, sg, su) = (
        fbuf(TOP_K * inter)?,
        fbuf(TOP_K * inter)?,
        fbuf(inter)?,
        fbuf(inter)?,
    );
    let mut ungated = moe.clone();
    ungated.shared_expert_gate = None;
    let bindings = MoeRecordBindings {
        in_x: &in_x,
        out_y: &out_y,
        router: MoeRouterBindings {
            in_logits: &dummy_l,
            expert_bias: &u_mw.expert_bias,
            selected_indices: &sel_idx,
            selected_weights: &sel_w,
        },
        experts: MoeExpertBindings {
            gate: (&u_mw.experts_gate).into(),
            up: (&u_mw.experts_up).into(),
            down: (&u_mw.experts_down).into(),
        },
        shared: MoeSharedExpertBindings {
            gate: (&u_mw.shared_gate).into(),
            up: (&u_mw.shared_up).into(),
            down: (&u_mw.shared_down).into(),
            expert_indices: &zero_idx,
        },
        scratch: MoeScratchBindings {
            expert_gate_buf: &eg,
            expert_up_buf: &eu,
            expert_out_buf: &eo,
            shared_gate_buf: &sg,
            shared_up_buf: &su,
        },
    };
    let exec = |dev: &Arc<dyn ComputeDevice>| -> Result<Vec<f32>> {
        let reg = KernelRegistry::new(Arc::clone(dev))?;
        let mut cmd = CommandStream::recording(Arc::clone(dev)).map_err(compute_err)?;
        ungated.record_experts(&mut cmd, &MoeKernels::from(&reg), &bindings)?;
        cmd.submit_and_wait().map_err(compute_err)?;
        let mut y = vec![0.0_f32; h];
        out_y.read_into(&mut y).map_err(compute_err)?;
        Ok(y)
    };
    let (sub_y, full_y) = (exec(&s_dyn)?, exec(real_gpu)?);
    assert!(s_dev.stats.max_any_binding.load(Ordering::Relaxed) <= cap_bytes);
    assert!(rel_l2_and_max_abs(&sub_y, &full_y).1 <= GPU_UNBANKED_MAX_ABS_TOL);
    Ok(())
}

fn encode_gguf_data(gt: GT, vals: &[f32]) -> Result<Vec<u8>> {
    let sb = vals.as_chunks::<QK_K>().0;
    let map_sb = |f: fn(&[f32; QK_K]) -> _| sb.iter().map(f).collect::<Vec<_>>();
    match gt {
        GT::F32 => Ok(vals.iter().flat_map(|v| v.to_le_bytes()).collect()),
        GT::Q4K => Ok(encode_q4_k_blocks(
            &sb.iter()
                .map(BlockQ4_K::quantize_superblock)
                .collect::<Vec<_>>(),
        )),
        GT::Q5K => Ok(encode_q5_k_blocks(
            &sb.iter()
                .map(BlockQ5_K::quantize_superblock)
                .collect::<Vec<_>>(),
        )),
        GT::Q6K => Ok(encode_q6_k_blocks(&map_sb(BlockQ6_K::quantize_superblock))),
        other => Err(Error::InvalidDType(format!("unexpected dtype {other:?}"))),
    }
}

fn build_16_expert_kquant_gguf(deepseek_sigmoid: bool) -> Result<Arc<GgufMappedStore>> {
    const H: u64 = 256;
    const E: u64 = NUM_EXPERTS as u64;
    let specs: &[(&str, &[u64], GT)] = &[
        ("token_embd.weight", &[H, 32], GT::Q4K),
        ("output_norm.weight", &[H], GT::F32),
        ("output.weight", &[H, 32], GT::Q6K),
        ("blk.0.attn_norm.weight", &[H], GT::F32),
        ("blk.0.ffn_norm.weight", &[H], GT::F32),
        ("blk.0.attn_q.weight", &[H, H], GT::Q4K),
        ("blk.0.attn_k.weight", &[H, H], GT::Q5K),
        ("blk.0.attn_v.weight", &[H, H], GT::Q5K),
        ("blk.0.attn_output.weight", &[H, H], GT::Q6K),
        ("blk.0.ffn_gate_exps.weight", &[H, H, E], GT::Q4K),
        ("blk.0.ffn_up_exps.weight", &[H, H, E], GT::Q5K),
        ("blk.0.ffn_down_exps.weight", &[H, H, E], GT::Q6K),
        ("blk.0.ffn_gate_shexp.weight", &[H, H], GT::Q4K),
        ("blk.0.ffn_up_shexp.weight", &[H, H], GT::Q4K),
        ("blk.0.ffn_down_shexp.weight", &[H, H], GT::Q6K),
    ];
    let mut entries = Vec::with_capacity(specs.len() + 2);
    for (idx, &(name, dims, gt)) in specs.iter().enumerate() {
        let seed = idx + 11;
        let n = usize::try_from(dims.iter().product::<u64>()).map_err(compute_err)?;
        let vals: Vec<f32> = if gt == GT::F32 && dims.len() == 1 {
            vec![1.0_f32; n]
        } else {
            (0..n)
                .map(|i| {
                    let sub = (i % QK_K).div_euclid(16);
                    let amp = [0.001_f32, 0.004, 0.012, 0.002][(seed + sub) % 4];
                    (small_f32((i * 13 + seed * 7 + sub * 5) % 23) - 11.0) * amp + 0.0002
                })
                .collect()
        };
        entries.push((
            name.to_owned(),
            dims.to_vec(),
            gt,
            encode_gguf_data(gt, &vals)?,
        ));
    }
    let mut gate_inp = vec![0.0_f32; NUM_EXPERTS * 256];
    for e in 0..NUM_EXPERTS {
        gate_inp[e * 256 + e] = 14.0;
    }
    entries.push((
        "blk.0.ffn_gate_inp.weight".to_owned(),
        vec![H, E],
        GT::F32,
        encode_gguf_data(GT::F32, &gate_inp)?,
    ));
    if deepseek_sigmoid {
        let bias: Vec<f32> = (0..NUM_EXPERTS)
            .map(|e| 0.01 + small_f32(e) * 0.003)
            .collect();
        entries.push((
            "blk.0.exp_probs_b.bias".to_owned(),
            vec![E],
            GT::F32,
            encode_gguf_data(GT::F32, &bias)?,
        ));
    }
    let meta_u32 = [
        ("qwen3moe.block_count", 1_u32),
        ("qwen3moe.embedding_length", 256),
        ("qwen3moe.context_length", 128),
        ("qwen3moe.vocab_size", 32),
        ("qwen3moe.feed_forward_length", 256),
        ("qwen3moe.attention.head_count", 4),
        ("qwen3moe.attention.head_count_kv", 4),
        ("qwen3moe.attention.key_length", 64),
        ("qwen3moe.expert_count", 16),
        ("qwen3moe.expert_used_count", 4),
        ("qwen3moe.expert_feed_forward_length", 256),
        ("qwen3moe.expert_shared_feed_forward_length", 256),
    ];
    let mut meta = vec![("general.architecture", MV::String("qwen3moe".to_owned()))];
    meta.extend(meta_u32.into_iter().map(|(k, v)| (k, MV::U32(v))));
    if deepseek_sigmoid {
        meta.extend([
            ("qwen3moe.expert_gating_func", MV::U32(2)),
            ("qwen3moe.expert_weights_norm", MV::Bool(true)),
            ("qwen3moe.expert_weights_scale", MV::F32(2.5)),
            ("qwen3moe.n_group", MV::U32(8)),
            ("qwen3moe.topk_group", MV::U32(4)),
        ]);
    }
    let refs: Vec<_> = entries
        .iter()
        .map(|(n, d, g, b)| (n.as_str(), d.as_slice(), *g, b.as_slice()))
        .collect();
    Ok(Arc::new(GgufMappedStore::from_vec(build_gguf_v3_bytes(
        &meta,
        &refs,
        GGUF_ALIGN_BYTES,
    )?)?))
}

#[test]
fn test_banked_kquant_gguf_moe_all_banks_gpu_and_cpu_parity() -> Result<()> {
    // 4 * 36,864 B forces heterogeneous banks: Q4_K gate -> 4, Q5_K up -> 6, Q6_K down -> 8!
    const KQ_CAP: u64 = 4 * 36_864;
    let real_gpu = select_real_gpu()?;
    let probes = make_probes(256, 31);
    let n_probes = probes.len() as u64;

    for (label, ds_sig) in [
        ("kquant_qwen_softmax", false),
        ("kquant_deepseek_sigmoid", true),
    ] {
        let store = build_16_expert_kquant_gguf(ds_sig)?;
        let mut u_model = load_model_from_gguf_store(Arc::clone(&real_gpu), &store, None, None)?;
        let b_dev = MobileSsboCapDevice::wrap(Arc::clone(&real_gpu), KQ_CAP, None, false);
        let mut b_model = load_model_from_gguf_store(b_dev.clone(), &store, None, None)?;
        if ds_sig {
            for m in [&mut u_model, &mut b_model] {
                m.config.n_group = 8;
                m.config.topk_group = 4;
                if let Some(MlpModule::Moe(moe)) = m.layers.get_mut(0).map(|l| &mut l.mlp) {
                    moe.is_softmax_routing = false;
                    moe.norm_topk = true;
                    moe.n_group = 8;
                    moe.topk_group = 4;
                    moe.routed_scaling = 2.5;
                }
            }
        }
        if let Some(MlpModule::Moe(moe)) = b_model.layers.first().map(|l| &l.mlp) {
            assert_routed_coverage_across_4_banks(moe, &probes);
        }
        let (mw_u, mw_b) = (moe_weights_at(&u_model, 0)?, moe_weights_at(&b_model, 0)?);
        assert!(!mw_u.is_expert_banked() && mw_b.max_routed_binding_bytes() <= KQ_CAP);
        assert_eq!(mw_b.experts_gate.kquant_scheme(), Some(WeightScheme::Q4K));
        assert_eq!(mw_b.experts_up.kquant_scheme(), Some(WeightScheme::Q5K));
        assert_eq!(mw_b.experts_down.kquant_scheme(), Some(WeightScheme::Q6K));
        assert_eq!(mw_b.experts_gate.expert_bank_count(), 4);
        assert_eq!(mw_b.experts_up.expert_bank_count(), 6);
        assert_eq!(mw_b.experts_down.expert_bank_count(), 8);
        b_dev.stats.reset();
        let (u_outs, b_outs, c_outs) = (
            run_single_moe_layer_gpu(&u_model, 0, &probes)?,
            run_single_moe_layer_gpu(&b_model, 0, &probes)?,
            run_single_moe_layer_cpu(&u_model, 0, &probes)?,
        );
        let (g_cnt, d_cnt, max_b) = b_dev.stats.snapshot();
        assert!(max_b <= KQ_CAP);
        assert_eq!((g_cnt, d_cnt), (10 * n_probes, 9 * n_probes));
        assert_batch_parity(label, &b_outs, &u_outs, &c_outs, KQUANT_CPU_MAX_REL_L2_TOL);
    }
    Ok(())
}

fn assert_mla_shadow_empty(rs: &RangeModelState, expected_len: usize) -> Result<()> {
    for ls in &rs.layers {
        let LayerState::Mla(c) = ls else {
            return Err(Error::Config("expected Mla layer state".to_owned()));
        };
        assert_eq!((c.len(), c.host_bytes()), (expected_len, 0));
        assert!(c.prefix_pages().is_empty() && c.tail_entries().is_empty());
    }
    Ok(())
}

fn range_req(seq_pos: usize, batch_tokens: usize, fill: f32) -> RemoteLayerRangeRequest {
    RemoteLayerRangeRequest {
        start_layer: 0,
        end_layer: 4,
        seq_pos,
        batch_tokens,
        hidden_size: 128,
        hidden_state: vec![fill; batch_tokens * 128],
        session_id: None,
        tokens: None,
        capture_speculative_snapshots: false,
    }
}

const fn lr(start: usize, end: usize, device: usize) -> LayerRange {
    LayerRange { start, end, device }
}

fn build_split_and_mono_pipelines(
    m0: &Arc<Model>,
    m1: Arc<Model>,
    mono: &Arc<Model>,
    policy: flm_common::policy::ExecutionPolicy,
) -> Result<(LayerRangePipeline, LayerRangePipeline)> {
    let (r0, r1, full) = (lr(0, 2, 0), lr(2, 4, 1), lr(0, 4, 0));
    let e0: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(m0),
        r0,
        policy.clone(),
    )?);
    let e1: Arc<dyn LayerRangeExecutor> =
        Arc::new(LocalLayerRangeExecutor::new(m1, r1, policy.clone())?);
    let em: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(mono),
        full,
        policy,
    )?);
    let plan = |ranges| DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges,
        embed_device: 0,
        head_device: 0,
    };
    Ok((
        LayerRangePipeline::new(Arc::clone(m0), plan(vec![r0, r1]), vec![e0, e1])?,
        LayerRangePipeline::new(Arc::clone(mono), plan(vec![full]), vec![em])?,
    ))
}

#[test]
fn test_gpu_worker_deepseek_mla_arena_and_zero_host_kv_shadow() -> Result<()> {
    assert!(GpuDecodeState::required_arena_words_for_mla_heads(128) > 5 * LEGACY_SMALL_ARENA_WORDS);
    let real_gpu = select_real_gpu()?;
    let cfg = ModelConfig::from_json_str(DEEPSEEK_4L_JSON)?;
    let cap_gpu: Arc<dyn ComputeDevice> =
        MobileSsboCapDevice::wrap(Arc::clone(&real_gpu), 4 * 4_096, None, false);
    let banked = Arc::new(build_seeded_random_model(cap_gpu, &cfg, 0xD5_0671));
    let mono = Arc::new(build_seeded_random_model(
        Arc::clone(&real_gpu),
        &cfg,
        0xD5_0671,
    ));
    assert!(
        banked
            .layers
            .iter()
            .all(|l| matches!(l.attention, AttentionModule::Mla(_)))
    );

    let full = lr(0, 4, 0);
    let expected_arena = GpuDecodeState::required_arena_words_for_model(&banked);
    assert!(expected_arena > LEGACY_SMALL_ARENA_WORDS);
    let gpu_res = GpuLayerRangeResources::try_new(&banked, full)?
        .ok_or_else(|| Error::Compute("expected GPU resources".to_owned()))?;
    assert!(gpu_res.arena_words() >= expected_arena);

    let policy = f32_kv_policy(&banked)?;
    let mut rs = RangeModelState::for_range(&banked, &policy, full);
    let _r6 = gpu_res.forward_range_gpu(&banked, &range_req(0, 6, 0.05), 0, &mut rs)?;
    assert_mla_shadow_empty(&rs, 6)?;
    rs.truncate_to(3)?;
    let _r2 = gpu_res.forward_range_gpu(&banked, &range_req(3, 2, 0.03), 0, &mut rs)?;
    assert_mla_shadow_empty(&rs, 5)?;
    rs.reset_in_place();
    for ls in &mut rs.layers {
        if let LayerState::Mla(c) = ls {
            c.push(&[0.25_f32; 64], &[0.1_f32; 16]);
            assert!(c.host_bytes() > 0);
        }
    }
    let _r1 = gpu_res.forward_range_gpu(&banked, &range_req(1, 1, 0.02), 0, &mut rs)?;
    assert_mla_shadow_empty(&rs, 2)?;

    let mut sparse_m1 = clone_model_to_device(&banked, Arc::clone(&banked.context));
    let plans = sparse_m1.spec().layers.clone();
    for (slot, plan) in sparse_m1.layers.iter_mut().zip(&plans).take(2) {
        *slot = DecoderLayer::inactive_placeholder(plan, &cfg);
    }
    sparse_m1.norm = RmsNorm::empty_placeholder(1e-6);
    sparse_m1.lm_head = QuantLinear::zeros_with_group_size(0, 0, 64);
    let (mut split, mut mono_p) =
        build_split_and_mono_pipelines(&banked, Arc::new(sparse_m1), &mono, policy)?;
    let (mut s_log, mut m_log, mut multi) =
        (vec![0.0_f32; 64], vec![0.0_f32; 64], vec![0.0_f32; 192]);
    split.forward(&[1, 5, 9, 13, 17], &mut s_log)?;
    mono_p.forward(&[1, 5, 9, 13, 17], &mut m_log)?;
    assert!(rel_l2_and_max_abs(&s_log, &m_log).1 <= GPU_UNBANKED_MAX_ABS_TOL);
    split.forward_multi_step_logits(&[21, 25, 29], &mut multi)?;
    split.rollback_to(5)?;
    split.forward(&[33], &mut s_log)?;
    mono_p.forward(&[33], &mut m_log)?;
    assert!(rel_l2_and_max_abs(&s_log, &m_log).1 <= GPU_UNBANKED_MAX_ABS_TOL);
    Ok(())
}

#[test]
fn test_gpu_worker_qwen_kda_gqa_moe_prefill_single_snapshot_and_spec_rollback() -> Result<()> {
    const PREFILL_LEN: usize = 32;
    const VOCAB: usize = 64;
    assert_eq!(MAX_SPECULATIVE_KDA_SNAPSHOT_BATCH, 16);
    let real_gpu = select_real_gpu()?;
    let cfg = ModelConfig::from_json_str(QWEN_HYBRID_4L_JSON)?;
    let cap_gpu: Arc<dyn ComputeDevice> =
        MobileSsboCapDevice::wrap(Arc::clone(&real_gpu), 4 * 4_096, None, false);
    let worker = Arc::new(build_seeded_random_model(cap_gpu, &cfg, 0x35_F1A5));
    let mono = Arc::new(build_seeded_random_model(
        Arc::clone(&real_gpu),
        &cfg,
        0x35_F1A5,
    ));
    let (mut kda_n, mut gqa_n) = (0usize, 0usize);
    for l in &worker.layers {
        kda_n += usize::from(matches!(l.attention, AttentionModule::Kda(_)));
        gqa_n += usize::from(matches!(l.attention, AttentionModule::Gqa(_)));
        assert!(matches!(l.mlp, MlpModule::Moe(_)));
    }
    assert_eq!(
        (
            kda_n,
            gqa_n,
            moe_weights_at(&worker, 0)?.max_expert_bank_count()
        ),
        (3, 1, 4)
    );

    let full = lr(0, 4, 0);
    let policy = f32_kv_policy(&worker)?;
    let gpu_res = GpuLayerRangeResources::try_new(&worker, full)?
        .ok_or_else(|| Error::Compute("expected GPU resources".to_owned()))?;
    let mut rs = RangeModelState::for_range(&worker, &policy, full);
    let _p = gpu_res.forward_range_gpu(&worker, &range_req(0, PREFILL_LEN, 0.04), 0, &mut rs)?;
    // Ordinary 32-token prefill captures ZERO KDA snapshots (no spurious GPU->CPU state download).
    assert!(rs.kda_snapshots.is_empty());
    for ls in &rs.layers {
        if let LayerState::Gqa(c) = ls {
            assert_eq!(
                (c.len(), c.stored_tokens(), c.has_device_allocation()),
                (PREFILL_LEN, 0, true)
            );
        }
    }
    // K = 4 speculative verify batch (`capture_speculative_snapshots = true`) captures pre-batch
    // pos 32 plus all 5 step positions [33..=37].
    let mut spec_req = range_req(PREFILL_LEN, 5, 0.03);
    spec_req.capture_speculative_snapshots = true;
    let _s = gpu_res.forward_range_gpu(&worker, &spec_req, 0, &mut rs)?;
    assert_eq!(
        rs.kda_snapshots.keys().copied().collect::<Vec<_>>(),
        vec![32, 33, 34, 35, 36, 37]
    );

    let (mut split, mut mono_p) =
        build_split_and_mono_pipelines(&worker, Arc::clone(&worker), &mono, policy)?;
    let prompt: Vec<u32> = (0..PREFILL_LEN)
        .map(|i| u32::try_from((i * 3 + 1) % VOCAB).unwrap_or(1))
        .collect();
    let (mut s_log, mut m_log, mut step_log) = (
        vec![0.0_f32; VOCAB],
        vec![0.0_f32; VOCAB],
        vec![0.0_f32; VOCAB],
    );
    split.forward(&prompt, &mut s_log)?;
    mono_p.forward(&prompt, &mut m_log)?;
    assert!(rel_l2_and_max_abs(&s_log, &m_log).1 <= GPU_UNBANKED_MAX_ABS_TOL);

    mono_p.forward(&[7], &mut step_log)?;
    let d0 = sample_greedy(&step_log)?;
    mono_p.forward(&[d0], &mut step_log)?;
    let d1 = sample_greedy(&step_log)?;
    mono_p.forward(&[d1], &mut m_log)?;
    let true_d2 = sample_greedy(&m_log)?;
    let wrong_d2 = (true_d2 + 1) % u32::try_from(VOCAB).unwrap_or(64);
    let d3 = (true_d2 + 5) % u32::try_from(VOCAB).unwrap_or(64);

    let mut spec_log = vec![0.0_f32; VOCAB];
    let spec = split.verify_speculative_draft_batch(7, &[d0, d1, wrong_d2, d3], &mut spec_log)?;
    assert_eq!(
        (spec.draft_accepted_count, spec.committed_seq_pos),
        (2, PREFILL_LEN + 3)
    );
    assert!(rel_l2_and_max_abs(&spec_log, &m_log).1 <= GPU_UNBANKED_MAX_ABS_TOL);

    let bonus = spec.accepted_tokens[2];
    split.forward(&[bonus, 19], &mut s_log)?;
    mono_p.forward(&[bonus, 19], &mut m_log)?;
    assert!(rel_l2_and_max_abs(&s_log, &m_log).1 <= GPU_UNBANKED_MAX_ABS_TOL);

    let mut reuse_tokens = prompt;
    reuse_tokens.extend_from_slice(&[23, 41]);
    let (reused, _) = split.forward_reusing_prefix(&reuse_tokens, &mut s_log)?;
    assert_eq!(reused, PREFILL_LEN);
    mono_p.begin_sequence();
    mono_p.forward(&reuse_tokens, &mut m_log)?;
    assert!(rel_l2_and_max_abs(&s_log, &m_log).1 <= GPU_UNBANKED_MAX_ABS_TOL);
    Ok(())
}
