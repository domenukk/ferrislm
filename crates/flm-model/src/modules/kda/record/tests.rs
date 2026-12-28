use std::sync::Arc;

use flm_ops::{
    kernels::kda::{
        KDA_HEAD_DIM, KDA_NUM_HEADS, KdaRecurrentRmsnormGatedCpuInputs,
        KdaRecurrentRmsnormGatedParams, kda_recurrent_rmsnorm_gated_cpu,
    },
    registry::KernelRegistry,
};
use gpu_compute::{CommandStream, ComputeDevice, TypedBuffer};

use super::{KdaAttention, KdaRecordKernels};
use crate::modules::ComputeResultExt;

const ERR_DIM_OVERFLOW: &str = "KDA test dimension overflow";

fn usize_to_u16(value: usize) -> flm_common::Result<u16> {
    u16::try_from(value)
        .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_DIM_OVERFLOW}: {e}")))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn test_kda_record_recurrent_rmsnorm_gated_stream_parity() -> flm_common::Result<()> {
    let ctx = match gpu_compute::vulkan::context::Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            flm_testkit::gpu::skip_without_vulkan(&err.to_string());
            return Ok(());
        }
    };
    let device: Arc<dyn ComputeDevice> = Arc::new(ctx);
    let registry = KernelRegistry::new(Arc::clone(&device))?;
    let compiled = KdaAttention::compile_recurrent_rmsnorm_gated_kernel(device.as_ref(), false)?;
    let mut kernels = KdaRecordKernels::from(&registry);
    kernels.kda_recurrent_rmsnorm_gated = compiled.as_ref();

    let proj_dim = KDA_NUM_HEADS * KDA_HEAD_DIM;
    let state_len = KDA_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM;
    let mut state_cpu = Vec::with_capacity(state_len);
    for i in 0..state_len {
        let rem = usize_to_u16(i % 251)?;
        state_cpu.push(((f32::from(rem) / 125.0) - 1.0) * 0.05);
    }
    let mut norm_weight = Vec::with_capacity(KDA_HEAD_DIM);
    for i in 0..KDA_HEAD_DIM {
        let rem = usize_to_u16(i)?;
        norm_weight.push(0.9 + 0.2 * (f32::from(rem) / 128.0));
    }

    let state_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &state_cpu).compute()?;
    let nw_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &norm_weight).compute()?;

    let num_heads_u32 = u32::try_from(KDA_NUM_HEADS)
        .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_DIM_OVERFLOW}: {e}")))?;
    let head_dim_u32 = u32::try_from(KDA_HEAD_DIM)
        .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_DIM_OVERFLOW}: {e}")))?;
    let params = KdaRecurrentRmsnormGatedParams {
        num_heads: num_heads_u32,
        head_dim: head_dim_u32,
        eps: 1.0e-6,
        use_silu: 1,
    };

    for step in 0..4usize {
        let base = step * 31;
        let mut q = Vec::with_capacity(proj_dim);
        let mut k = Vec::with_capacity(proj_dim);
        let mut v = Vec::with_capacity(proj_dim);
        let mut decay = Vec::with_capacity(proj_dim);
        let mut gate = Vec::with_capacity(proj_dim);
        for i in 0..proj_dim {
            q.push(((f32::from(usize_to_u16((i + base) % 199)?) / 99.5) - 1.0) * 0.2);
            k.push(((f32::from(usize_to_u16((i + base + 7) % 197)?) / 98.5) - 1.0) * 0.2);
            v.push(((f32::from(usize_to_u16((i + base + 13) % 193)?) / 96.5) - 1.0) * 0.3);
            decay.push(0.88 + 0.1 * (f32::from(usize_to_u16((i + base) % 100)?) / 100.0));
            gate.push(((f32::from(usize_to_u16((i + base + 29) % 181)?) / 90.5) - 1.0) * 0.7);
        }
        let mut beta = Vec::with_capacity(KDA_NUM_HEADS);
        for i in 0..KDA_NUM_HEADS {
            beta.push(0.25 + 0.5 * (f32::from(usize_to_u16((i + step) % 16)?) / 16.0));
        }
        let mut out_cpu = vec![0.0_f32; proj_dim];

        kda_recurrent_rmsnorm_gated_cpu(&mut KdaRecurrentRmsnormGatedCpuInputs {
            q: &q,
            k: &k,
            v: &v,
            decay: &decay,
            beta: &beta,
            state: &mut state_cpu,
            norm_weight: &norm_weight,
            gate: &gate,
            out: &mut out_cpu,
            params,
        });

        let q_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &q).compute()?;
        let k_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &k).compute()?;
        let v_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &v).compute()?;
        let d_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &decay).compute()?;
        let b_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &beta).compute()?;
        let g_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &gate).compute()?;
        let out_buf = TypedBuffer::<f32>::storage(device.as_ref(), proj_dim).compute()?;

        let mut cmd = CommandStream::recording(Arc::clone(&device)).compute()?;
        kernels.record_recurrent_rmsnorm_gated_step(
            &mut cmd,
            &[
                &q_buf, &k_buf, &v_buf, &d_buf, &b_buf, &state_buf, &nw_buf, &g_buf, &out_buf,
            ],
            &params,
        )?;
        cmd.submit_and_wait().compute()?;

        let y_gpu = out_buf.read().compute()?;
        let max_y_err = y_gpu
            .iter()
            .zip(out_cpu.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_y_err < 1.0e-6,
            "step {step} KDA record output y max_err {max_y_err:.3e} >= 1e-6"
        );
    }

    let gpu_state_out = state_buf.read().compute()?;
    let max_state_err = gpu_state_out
        .iter()
        .zip(state_cpu.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_state_err < 1.0e-6,
        "final KDA record state_s max_err {max_state_err:.3e} >= 1e-6"
    );
    Ok(())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn test_kda_recurrent_8warp_sg16_parity() -> flm_common::Result<()> {
    let ctx = match gpu_compute::vulkan::context::Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            flm_testkit::gpu::skip_without_vulkan(&err.to_string());
            return Ok(());
        }
    };
    let device: Arc<dyn ComputeDevice> = Arc::new(ctx);
    let registry = KernelRegistry::new(Arc::clone(&device))?;
    let kernels = KdaRecordKernels::from(&registry);

    let num_heads: usize = 4;
    let proj_dim = num_heads * KDA_HEAD_DIM;
    let state_len = num_heads * KDA_HEAD_DIM * KDA_HEAD_DIM;
    let mut state_cpu = Vec::with_capacity(state_len);
    for i in 0..state_len {
        state_cpu.push(((f32::from(usize_to_u16(i % 251)?) / 125.0) - 1.0) * 0.05);
    }
    let mut norm_weight = Vec::with_capacity(KDA_HEAD_DIM);
    for i in 0..KDA_HEAD_DIM {
        norm_weight.push(0.9 + 0.2 * (f32::from(usize_to_u16(i)?) / 128.0));
    }

    let state_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &state_cpu).compute()?;
    let nw_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &norm_weight).compute()?;

    for step in 0..4usize {
        let use_silu = u32::from(step % 2 == 0);
        let cpu_params = KdaRecurrentRmsnormGatedParams {
            num_heads: 4,
            head_dim: 128,
            eps: 1.0e-6,
            use_silu,
        };
        let gpu_params = KdaRecurrentRmsnormGatedParams {
            use_silu: use_silu | super::super::decode_fused::RECURRENT_FORCE_SG16_BIT,
            ..cpu_params
        };
        let base = step * 37;
        let mk = |off: usize, div: f32, scale: f32| -> flm_common::Result<Vec<f32>> {
            let mut out = Vec::with_capacity(proj_dim);
            for i in 0..proj_dim {
                out.push(((f32::from(usize_to_u16((i + base + off) % 199)?) / div) - 1.0) * scale);
            }
            Ok(out)
        };
        let q = mk(0, 99.5, 0.2)?;
        let k = mk(7, 99.5, 0.2)?;
        let v = mk(13, 99.5, 0.3)?;
        let mut decay = Vec::with_capacity(proj_dim);
        for i in 0..proj_dim {
            decay.push(0.88 + 0.1 * (f32::from(usize_to_u16((i + base) % 100)?) / 100.0));
        }
        let mut beta = Vec::with_capacity(num_heads);
        for i in 0..num_heads {
            beta.push(0.25 + 0.5 * (f32::from(usize_to_u16((i + step) % 16)?) / 16.0));
        }
        let gate = mk(29, 99.5, 0.7)?;
        let mut out_cpu = vec![0.0_f32; proj_dim];

        kda_recurrent_rmsnorm_gated_cpu(&mut KdaRecurrentRmsnormGatedCpuInputs {
            q: &q,
            k: &k,
            v: &v,
            decay: &decay,
            beta: &beta,
            state: &mut state_cpu,
            norm_weight: &norm_weight,
            gate: &gate,
            out: &mut out_cpu,
            params: cpu_params,
        });

        let q_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &q).compute()?;
        let k_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &k).compute()?;
        let v_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &v).compute()?;
        let d_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &decay).compute()?;
        let b_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &beta).compute()?;
        let g_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &gate).compute()?;
        let out_buf = TypedBuffer::<f32>::storage(device.as_ref(), proj_dim).compute()?;

        let mut cmd = CommandStream::recording(Arc::clone(&device)).compute()?;
        let used = super::super::decode_fused::try_record_recurrent_8warp_step(
            &mut cmd,
            kernels.qmv,
            &[
                &q_buf, &k_buf, &v_buf, &d_buf, &b_buf, &state_buf, &nw_buf, &g_buf, &out_buf,
            ],
            &gpu_params,
        )?;
        assert!(
            used,
            "kda_recurrent_8warp fast path should engage on Vulkan"
        );
        cmd.submit_and_wait().compute()?;

        let y_gpu = out_buf.read().compute()?;
        let max_y_err = y_gpu
            .iter()
            .zip(out_cpu.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_y_err < 1.0e-6,
            "step {step} sg16 recurrent output y max_err {max_y_err:.3e} >= 1e-6"
        );
    }

    let gpu_state_out = state_buf.read().compute()?;
    let max_state_err = gpu_state_out
        .iter()
        .zip(state_cpu.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_state_err < 1.0e-6,
        "final sg16 recurrent state_s max_err {max_state_err:.3e} >= 1e-6"
    );
    Ok(())
}

#[derive(Debug)]
struct CappedBindingsDevice {
    inner: Arc<dyn ComputeDevice>,
    caps: gpu_compute::DeviceCaps,
}

impl ComputeDevice for CappedBindingsDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn backend_kind(&self) -> gpu_compute::BackendKind {
        self.inner.backend_kind()
    }

    fn supports_spirv(&self) -> bool {
        self.inner.supports_spirv()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn caps(&self) -> &gpu_compute::DeviceCaps {
        &self.caps
    }

    fn alloc(
        &self,
        desc: &gpu_compute::BufferDesc,
    ) -> Result<Arc<dyn gpu_compute::DeviceBuffer>, gpu_compute::DeviceError> {
        self.inner.alloc(desc)
    }

    fn compile(
        &self,
        spec: &gpu_compute::KernelSpec<'_>,
    ) -> Result<Arc<dyn gpu_compute::ComputeKernel>, gpu_compute::DeviceError> {
        self.inner.compile(spec)
    }

    fn recorder(&self) -> Result<Box<dyn gpu_compute::CommandRecorder>, gpu_compute::DeviceError> {
        self.inner.recorder()
    }

    fn enqueue_read(
        &self,
        buffer: &dyn gpu_compute::DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<gpu_compute::ReadbackTicket, gpu_compute::DeviceError> {
        self.inner.enqueue_read(buffer, offset, len)
    }

    fn poll_read(
        &self,
        ticket: gpu_compute::ReadbackTicket,
    ) -> Result<Option<Vec<u8>>, gpu_compute::DeviceError> {
        self.inner.poll_read(ticket)
    }
}

fn make_test_qlin(in_f: usize, out_f: usize, seed: u32) -> crate::modules::linear::QuantLinear {
    let words = out_f * (in_f >> 3);
    let groups = out_f * (in_f >> 6);
    let mut w_q = Vec::with_capacity(words);
    let mut base = seed % 15;
    for _ in 0..words {
        let mut word = 0_u32;
        for nib in 0..8_u32 {
            let q = ((base + nib) % 15) + 1;
            word |= q << (nib * 4);
        }
        w_q.push(word);
        base = (base + 2) % 15;
    }
    let scales = vec![half::bf16::from_f32(0.02); groups];
    let biases = vec![half::bf16::from_f32(-0.16); groups];
    crate::modules::linear::QuantLinear::new(in_f, out_f, 64, w_q, scales, biases)
}

fn make_periodic_f32(
    len: usize,
    start: u8,
    step: u8,
    modulus: u8,
    half_span: f32,
    scale: f32,
) -> Vec<f32> {
    (0..len)
        .scan(start, |state, _| {
            let v = f32::from(*state);
            *state = (*state + step) % modulus;
            Some((v / half_span - 1.0) * scale)
        })
        .collect()
}

#[test]
fn test_kda_record_browser_webgpu_10_bindings_parity() -> flm_common::Result<()> {
    use flm_common::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind};

    use crate::{
        ModelConfig,
        model::{
            AttentionModule, DecoderLayer, ForwardParams, GraphWeights, LayerState,
            LayerTokenScratch, MlpModule, Model, ScratchRegionPool,
        },
        modules::{
            dense_mlp::DenseMlp,
            kda::{KdaCpuWeights, KdaProjections},
            norm::RmsNorm,
        },
    };

    const HIDDEN: usize = 64;
    const HEADS: usize = 2;
    const HEAD_DIM: usize = 128;
    const PROJ: usize = HEADS * HEAD_DIM;
    const INTER: usize = 128;
    const VOCAB: usize = 64;
    const BROWSER_WEBGPU_MAX_BINDINGS: u32 = 10;

    let make_qlin = make_test_qlin;

    for disjoint_rw in [true, false] {
        let inner: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let mut caps = inner.caps().clone();
        caps.max_bindings_per_dispatch = BROWSER_WEBGPU_MAX_BINDINGS;
        caps.supports_aliased_storage_bindings = !disjoint_rw;
        caps.subgroup = gpu_compute::SubgroupSupport {
            subgroup_size: 1,
            supports_basic: false,
            supports_arithmetic: false,
        };
        let dev: Arc<dyn ComputeDevice> = Arc::new(CappedBindingsDevice { inner, caps });

        let kda = KdaAttention::new(
            KdaProjections {
                q_proj: make_qlin(HIDDEN, PROJ, 3),
                k_proj: make_qlin(HIDDEN, PROJ, 7),
                v_proj: make_qlin(HIDDEN, PROJ, 11),
                f_proj: make_qlin(HIDDEN, PROJ, 13),
                b_proj: make_qlin(HIDDEN, HEADS, 17),
                g_proj: make_qlin(HIDDEN, PROJ, 19),
                o_proj: make_qlin(PROJ, HIDDEN, 23),
            },
            KdaCpuWeights {
                q_conv_weight: make_periodic_f32(PROJ * 4, 0, 1, 29, 14.5, 0.25),
                k_conv_weight: make_periodic_f32(PROJ * 4, 5, 1, 31, 15.5, 0.25),
                v_conv_weight: make_periodic_f32(PROJ * 4, 9, 1, 37, 18.5, 0.25),
                a_log: vec![-1.5_f32; HEADS],
                dt_bias: vec![0.1_f32; PROJ],
                o_norm: RmsNorm::new(HEAD_DIM, 1e-6, vec![1.05_f32; HEAD_DIM]),
            },
        )
        .with_qwen_mode(true);

        let dense = DenseMlp::new(
            make_qlin(HIDDEN, INTER, 29),
            make_qlin(HIDDEN, INTER, 31),
            make_qlin(INTER, HIDDEN, 37),
        );
        let plan = LayerPlan {
            layer_idx: LayerIdx::new(0),
            attention: AttentionKind::Kda,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        };
        let layer = DecoderLayer {
            layer_idx: LayerIdx::new(0),
            plan,
            input_layernorm: RmsNorm::new(HIDDEN, 1e-6, vec![1.0_f32; HIDDEN]),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Kda(kda),
            post_attention_layernorm: RmsNorm::new(HIDDEN, 1e-6, vec![1.0_f32; HIDDEN]),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Dense(Box::new(dense)),
            prerouter: None,
        };
        let mut cfg = ModelConfig::from_json_str(
            &flm_testkit::TinyModelSpec::default().config_json_string(),
        )?;
        cfg.hidden_size = HIDDEN;
        cfg.vocab_size = VOCAB;
        cfg.num_hidden_layers = 1;

        let model = Model::new(
            Arc::clone(&dev),
            cfg,
            vec![plan],
            make_qlin(HIDDEN, VOCAB, 41),
            vec![layer],
            RmsNorm::new(HIDDEN, 1e-6, vec![1.0_f32; HIDDEN]),
            make_qlin(HIDDEN, VOCAB, 43),
        );

        let h_init: Vec<f32> = make_periodic_f32(HIDDEN, 5, 13, 53, 26.5, 0.5);
        let mut cpu_h = h_init.clone();
        let mut cpu_state = model.create_state();
        let mut h_norm = vec![0.0_f32; HIDDEN];
        let mut h_attn = vec![0.0_f32; HIDDEN];
        let mut m_in = vec![0.0_f32; HIDDEN];
        let mut h_mlp = vec![0.0_f32; HIDDEN];
        {
            let mut scratch = LayerTokenScratch {
                h_norm: &mut h_norm,
                h_attn: &mut h_attn,
                m_in: &mut m_in,
                h_mlp: &mut h_mlp,
            };
            model.layers[0].forward_token(
                &mut cpu_h,
                &mut cpu_state.layers[0],
                None,
                &mut scratch,
            )?;
        }

        let mut gpu_state = model.create_state();
        if let LayerState::Kda {
            conv_q,
            conv_k,
            conv_v,
            ssm,
        } = &mut gpu_state.layers[0]
        {
            conv_q.allocate_device(dev.as_ref())?;
            conv_k.allocate_device(dev.as_ref())?;
            conv_v.allocate_device(dev.as_ref())?;
            ssm.allocate_device(dev.as_ref())?;
        }
        let kernels = KernelRegistry::new(Arc::clone(&dev))?;
        let weights = GraphWeights::upload(&model)?;
        let h_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &h_init).compute()?;
        let arena = TypedBuffer::<u32>::storage(dev.as_ref(), 64 * 1024).compute()?;
        let region_pool = ScratchRegionPool::new();
        let out_logits = TypedBuffer::<f32>::storage(dev.as_ref(), VOCAB).compute()?;
        let clip_counter = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[0_u32]).compute()?;

        let mut cmd = CommandStream::recording(Arc::clone(&dev)).compute()?;
        {
            let params = ForwardParams {
                kernels: &kernels,
                weights: &weights,
                state: &gpu_state,
                h_buf: &h_buf,
                arena: &arena,
                region_pool: disjoint_rw.then_some(&region_pool),
                out_logits: &out_logits,
                hidden_clip: model.hidden_clip,
                clip_counter_buf: Some(&clip_counter),
                out_token_id: None,
                slot_pool: None,
                profiler: None,
                taps: None,
            };
            model.record_layer_dense(&mut cmd, &params, LayerIdx::new(0))?;
        }
        cmd.submit_and_wait().compute()?;

        let gpu_h = h_buf.read().compute()?;
        let max_err = cpu_h
            .iter()
            .zip(gpu_h.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1.0e-4,
            "KDA decode under max_bindings=10 (disjoint_rw={disjoint_rw}) diverged from CPU reference: max_err={max_err:.6} cpu0..4={:?} gpu0..4={:?}",
            &cpu_h[..4],
            &gpu_h[..4]
        );
    }
    Ok(())
}
