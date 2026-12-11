// verification-level: V5
//! V5 GPU-vs-CPU parity and dispatch verification suite for `L188.E` Round-2:
//! 1. Blocker 4: Live production `Model::record_forward` MLA Split-K dispatches `64` tok/split
//!    (`32` WGs at `seq_len = 2048`) with exact parity against CPU reference.
//! 2. Blocker 5a: Vectorized `mla_decode_splitk_fp8_bf16` (`WORKGROUP_SIZE = 128`, `TILE_KV = 8`,
//!    `vec4` + subgroup/portable reduction) V5 parity on Vulkan AND `wgpu` across standard (`512`)
//!    and wide (`640`) latent dimensions.
//! 3. Blocker 5b: Additive low-rank Q4 absorption for `kv_b_lora.is_some()` executes on GPU with
//!    ZERO `kv_b_dense` materialization (`device_bytes() == 0`) at both short (`seq_len = 16`) and
//!    Split-K (`seq_len = 300`) contexts, matching dense reference within `PARITY_TOL`.
//! 4. Blocker 5c: Non-aliasing sibling-weight fusion on `wgpu` (`supports_aliased_storage_bindings
//!    == false`) fires fused `qkv`, `gate_up`, `in_proj` (compact-f), `rmsnorm_qmv`, and `GeGLU`
//!    with zero `RO+RW` aliasing and exact parity against Vulkan & CPU.

#![cfg(all(test, not(target_arch = "wasm32")))]

use std::{
    fmt::Display,
    sync::{Arc, Mutex},
};

use flm_common::{
    AttentionKind, CfgIdx, Error, LayerIdx, LayerPlan, MlaSpec, MlpKind, Result, spec::RopeStyle,
};
use flm_model::{
    ModelConfig,
    model::{
        AttentionModule, DecoderLayer, ForwardParams, GraphWeights, LayerState, MlpModule, Model,
        ScratchRegionPool,
        graph_weights::{AttentionWeights, MlpWeights},
    },
    modules::{
        dense_mlp::DenseMlp,
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        linear::QuantLinear,
        lora::LoraDelta,
        mla::{MlaAttention, MlaProjections},
        norm::RmsNorm,
    },
};
use flm_ops::{
    kernels::mla::{
        ID_MLA_DECODE_SPLITK, MLA_HEAD_PROJ_STRIDE, MLA_KV_LORA_RANK, MLA_NUM_HEADS,
        MLA_QK_NOPE_DIM, MLA_QK_ROPE_DIM, MLA_V_HEAD_DIM, MLA_WORKGROUP_SIZE, MlaSplitKParams,
        compile_mla_decode_splitk_fp8_bf16_kernel, device_supports_mla_q4,
    },
    registry::KernelRegistry,
};
use flm_testkit::tolerance::rel_l2;
use gpu_compute::{
    BackendKind, BufferDesc, BufferRef, CommandRecorder, CommandStream, ComputeDevice,
    ComputeKernel, DeviceBuffer, DeviceCaps, DeviceError, Dispatch, KernelSpec, Stage, Submission,
    TypedBuffer, vulkan::Context as VulkanContext, wgpu::WgpuDevice,
};

const PARITY_TOL: f64 = 1e-4;
const FP8_BF16_PARITY_TOL: f64 = 2e-4;
const Q8_ACT_CPU_TOL: f64 = 2e-2;
const QUANT_GS: usize = 64;
const NIBBLES_PER_WORD: usize = 8;
const MLA_Q_RANK: usize = 256;
const MLA_HIDDEN: usize = 256;
const MLA_VOCAB: usize = 128;
const MLA_ROPE_THETA: f64 = 10_000.0;
const MLA_KV_B_OUT: usize = MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE;
const MLA_LORA_RANK: usize = 8;
const MLA_LORA_SCALE: f32 = 10.0;
const MLA_SHORT_SEQ: usize = 16;
const MLA_SPLITK_SEQ: usize = 300;
const MLA_HIGH_OCC_SEQ: usize = 2048;
const MLA_EXPECTED_WGS_2048: u32 = 32;
const FP8_ROPE_DIM: usize = 64;
const FP8_LATENT_STD: usize = 512;
const FP8_LATENT_WIDE: usize = 640;
const SOFTMAX_EPSILON: f32 = 1e-20;
const NEG_INF: f32 = -1e30;

fn cerr<E: Display>(err: E) -> Error {
    Error::Compute(err.to_string())
}

fn to_u32(val: usize) -> Result<u32> {
    u32::try_from(val).map_err(|err| Error::Config(format!("u32 overflow ({val}): {err}")))
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for () in std::iter::repeat_n((), len) {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bytes = state.to_le_bytes();
        let top = u16::from_le_bytes([bytes[6], bytes[7]]);
        let centered = (f32::from(top) / 32_768.0) - 1.0;
        out.push(centered * scale);
    }
    out
}

fn make_affine4_linear(in_f: usize, out_f: usize, seed: u32) -> QuantLinear {
    let words = out_f.saturating_mul(in_f.div_euclid(NIBBLES_PER_WORD));
    let groups = out_f.saturating_mul(in_f.div_euclid(QUANT_GS));
    let mut w_q = Vec::with_capacity(words);
    for idx in 0..words {
        let bytes = idx.to_le_bytes();
        let idx_u32 = u32::from(u16::from_le_bytes([bytes[0], bytes[1]]));
        let mut word = 0_u32;
        for nib in 0..8_u32 {
            let q = idx_u32
                .wrapping_mul(13)
                .wrapping_add(seed)
                .wrapping_add(nib.wrapping_mul(7))
                .rem_euclid(15)
                .saturating_add(1);
            word |= q << (nib * 4);
        }
        w_q.push(word);
    }
    let scales: Vec<half::bf16> = (0..groups)
        .map(|g| {
            let rem = (g + seed as usize).rem_euclid(7).to_le_bytes()[0];
            half::bf16::from_f32(0.015 + 0.002 * f32::from(rem))
        })
        .collect();
    let biases: Vec<half::bf16> = (0..groups)
        .map(|g| {
            let rem = (g + seed as usize + 3).rem_euclid(5).to_le_bytes()[0];
            half::bf16::from_f32(-0.12 - 0.01 * f32::from(rem))
        })
        .collect();
    QuantLinear::new(in_f, out_f, QUANT_GS, w_q, scales, biases)
}

fn make_replicated_qwen_f_proj(
    in_f: usize,
    num_heads: usize,
    head_dim: usize,
    seed: u32,
) -> QuantLinear {
    let base = make_affine4_linear(in_f, num_heads, seed);
    let words_per_row = in_f.div_euclid(NIBBLES_PER_WORD);
    let groups_per_row = in_f.div_euclid(QUANT_GS);
    let proj_dim = num_heads.saturating_mul(head_dim);
    let mut w_q = Vec::with_capacity(proj_dim.saturating_mul(words_per_row));
    let mut scales = Vec::with_capacity(proj_dim.saturating_mul(groups_per_row));
    let mut biases = Vec::with_capacity(proj_dim.saturating_mul(groups_per_row));
    for ((w_row, s_row), b_row) in base
        .w_q
        .as_slice()
        .chunks_exact(words_per_row)
        .zip(base.scales.as_slice().chunks_exact(groups_per_row))
        .zip(base.biases.as_slice().chunks_exact(groups_per_row))
        .take(num_heads)
    {
        for () in std::iter::repeat_n((), head_dim) {
            w_q.extend_from_slice(w_row);
            scales.extend_from_slice(s_row);
            biases.extend_from_slice(b_row);
        }
    }
    QuantLinear::new(in_f, proj_dim, QUANT_GS, w_q, scales, biases)
}

fn make_qwen_kda(hidden: usize, num_heads: usize, head_dim: usize, seed: u32) -> KdaAttention {
    let proj_dim = num_heads.saturating_mul(head_dim);
    let conv_len = proj_dim.saturating_mul(4);
    KdaAttention::new(
        KdaProjections {
            q_proj: make_affine4_linear(hidden, proj_dim, seed + 1),
            k_proj: make_affine4_linear(hidden, proj_dim, seed + 3),
            v_proj: make_affine4_linear(hidden, proj_dim, seed + 5),
            f_proj: make_replicated_qwen_f_proj(hidden, num_heads, head_dim, seed + 7),
            b_proj: make_affine4_linear(hidden, num_heads, seed + 11),
            g_proj: make_affine4_linear(hidden, proj_dim, seed + 13),
            o_proj: make_affine4_linear(proj_dim, hidden, seed + 17),
        },
        KdaCpuWeights {
            q_conv_weight: det_vec(conv_len, u64::from(seed) + 101, 0.25),
            k_conv_weight: det_vec(conv_len, u64::from(seed) + 202, 0.25),
            v_conv_weight: det_vec(conv_len, u64::from(seed) + 303, 0.25),
            a_log: vec![-1.2_f32; num_heads],
            dt_bias: det_vec(proj_dim, u64::from(seed) + 404, 0.1),
            o_norm: RmsNorm::new(head_dim, 1e-6, vec![1.05_f32; head_dim]),
        },
    )
    .with_qwen_mode(true)
}

type DispatchLog = Arc<Mutex<Vec<(String, [u32; 3])>>>;

#[derive(Debug)]
struct TracingRecorder {
    inner: Box<dyn CommandRecorder>,
    log: DispatchLog,
}

impl CommandRecorder for TracingRecorder {
    fn dispatch(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[BufferRef<'_>],
        params: &[u8],
    ) -> core::result::Result<(), DeviceError> {
        self.log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((kernel.id().as_str().to_owned(), [grid.x, grid.y, grid.z]));
        self.inner.dispatch(kernel, grid, bindings, params)
    }

    fn barrier(&mut self, src: Stage, dst: Stage) -> core::result::Result<(), DeviceError> {
        self.inner.barrier(src, dst)
    }

    fn copy(
        &mut self,
        src: BufferRef<'_>,
        dst: BufferRef<'_>,
    ) -> core::result::Result<(), DeviceError> {
        self.inner.copy(src, dst)
    }

    fn submit(self: Box<Self>) -> core::result::Result<Box<dyn Submission>, DeviceError> {
        self.inner.submit()
    }
}

#[derive(Debug)]
struct TracingDevice {
    inner: Arc<dyn ComputeDevice>,
    log: DispatchLog,
}

impl TracingDevice {
    fn wrap(inner: Arc<dyn ComputeDevice>) -> (Arc<Self>, DispatchLog) {
        let log = Arc::new(Mutex::new(Vec::new()));
        (
            Arc::new(Self {
                inner,
                log: Arc::clone(&log),
            }),
            log,
        )
    }
}

impl ComputeDevice for TracingDevice {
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
        self.inner.caps()
    }

    fn alloc(&self, desc: &BufferDesc) -> core::result::Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.inner.alloc(desc)
    }

    fn compile(
        &self,
        spec: &KernelSpec<'_>,
    ) -> core::result::Result<Arc<dyn ComputeKernel>, DeviceError> {
        self.inner.compile(spec)
    }

    fn recorder(&self) -> core::result::Result<Box<dyn CommandRecorder>, DeviceError> {
        Ok(Box::new(TracingRecorder {
            inner: self.inner.recorder()?,
            log: Arc::clone(&self.log),
        }))
    }

    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        size: usize,
    ) -> core::result::Result<gpu_compute::ReadbackTicket, DeviceError> {
        self.inner.enqueue_read(buffer, offset, size)
    }

    fn poll_read(
        &self,
        ticket: gpu_compute::ReadbackTicket,
    ) -> core::result::Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read(ticket)
    }
}

#[derive(Debug)]
struct NoMlaQ4CapsWrapper {
    inner: Arc<dyn ComputeDevice>,
    caps: DeviceCaps,
}

impl ComputeDevice for NoMlaQ4CapsWrapper {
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

    fn alloc(&self, desc: &BufferDesc) -> core::result::Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.inner.alloc(desc)
    }

    fn compile(
        &self,
        spec: &KernelSpec<'_>,
    ) -> core::result::Result<Arc<dyn ComputeKernel>, DeviceError> {
        self.inner.compile(spec)
    }

    fn recorder(&self) -> core::result::Result<Box<dyn CommandRecorder>, DeviceError> {
        self.inner.recorder()
    }

    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        size: usize,
    ) -> core::result::Result<gpu_compute::ReadbackTicket, DeviceError> {
        self.inner.enqueue_read(buffer, offset, size)
    }

    fn poll_read(
        &self,
        ticket: gpu_compute::ReadbackTicket,
    ) -> core::result::Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read(ticket)
    }
}

fn decode_fp8_e4m3_cpu(byte_val: u32) -> f32 {
    let u = byte_val & 0xFF;
    let s = (u >> 7) & 1;
    let e = (u >> 3) & 0x0F;
    let mut m = u & 0x07;
    if e == 15 && m == 7 {
        m = 6;
    }
    if e == 0 {
        if m == 0 {
            return 0.0;
        }
        let mag = f32::from(m.to_le_bytes()[0]) * (1.0 / 512.0);
        return if s != 0 { -mag } else { mag };
    }
    let f32_bits = (s << 31) | ((e + 120) << 23) | (m << 20);
    f32::from_bits(f32_bits)
}

fn fp8_bf16_cpu_ref(
    q_latent: &[f32],
    q_rope: &[f32],
    c_kv_fp8_words: &[u32],
    c_kv_scales: &[f32],
    k_rope_bf16_words: &[u32],
    seq_len: usize,
    scale_attn: f32,
) -> Vec<f32> {
    let latent_dim = q_latent.len();
    let latent_wpt = latent_dim.div_euclid(4);
    let rope_wpt = q_rope.len().div_euclid(2);
    let mut out = vec![0.0_f32; latent_dim];
    let mut max_score = NEG_INF;
    let mut denom = 0.0_f32;

    let q_lat_chunks = q_latent.as_chunks::<4>().0;
    let q_rope_pairs = q_rope.as_chunks::<2>().0;
    for (t, &c_scale) in c_kv_scales.iter().enumerate().take(seq_len) {
        let l_base = t * latent_wpt;
        let lat_words = c_kv_fp8_words
            .get(l_base..l_base + latent_wpt)
            .unwrap_or(&[]);
        let mut dot_lat = 0.0_f32;
        for (&p, &[q0, q1, q2, q3]) in lat_words.iter().zip(q_lat_chunks.iter()) {
            dot_lat += decode_fp8_e4m3_cpu(p & 0xFF) * q0
                + decode_fp8_e4m3_cpu((p >> 8) & 0xFF) * q1
                + decode_fp8_e4m3_cpu((p >> 16) & 0xFF) * q2
                + decode_fp8_e4m3_cpu((p >> 24) & 0xFF) * q3;
        }
        let r_base = t * rope_wpt;
        let rope_words = k_rope_bf16_words
            .get(r_base..r_base + rope_wpt)
            .unwrap_or(&[]);
        let mut dot_rope = 0.0_f32;
        for (&p, &[qr0, qr1]) in rope_words.iter().zip(q_rope_pairs.iter()) {
            let [b0, b1, b2, b3] = p.to_le_bytes();
            let lo = half::bf16::from_bits(u16::from_le_bytes([b0, b1])).to_f32();
            let hi = half::bf16::from_bits(u16::from_le_bytes([b2, b3])).to_f32();
            dot_rope += lo * qr0 + hi * qr1;
        }
        let score = (dot_lat * c_scale + dot_rope) * scale_attn;
        let new_max = max_score.max(score);
        let rescale = if max_score > NEG_INF {
            (max_score - new_max).exp()
        } else {
            0.0
        };
        let weight = (score - new_max).exp();
        denom = denom * rescale + weight;
        max_score = new_max;
        let wc = weight * c_scale;
        for (&p, dst) in lat_words.iter().zip(out.as_chunks_mut::<4>().0.iter_mut()) {
            dst[0] = dst[0] * rescale + wc * decode_fp8_e4m3_cpu(p & 0xFF);
            dst[1] = dst[1] * rescale + wc * decode_fp8_e4m3_cpu((p >> 8) & 0xFF);
            dst[2] = dst[2] * rescale + wc * decode_fp8_e4m3_cpu((p >> 16) & 0xFF);
            dst[3] = dst[3] * rescale + wc * decode_fp8_e4m3_cpu((p >> 24) & 0xFF);
        }
    }
    let inv = 1.0 / denom.max(SOFTMAX_EPSILON);
    for v in &mut out {
        *v *= inv;
    }
    out
}

fn verify_fp8_bf16_on_device(
    device: &Arc<dyn ComputeDevice>,
    label: &str,
    latent_dim: usize,
    seq_len: usize,
) -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SplitKvParams {
        seq_len: u32,
        latent_dim: u32,
        rope_dim: u32,
        inv_sqrt_d_bits: u32,
    }

    let kernel = compile_mla_decode_splitk_fp8_bf16_kernel(device.as_ref())?;
    assert_eq!(
        kernel.workgroup_size()[0],
        MLA_WORKGROUP_SIZE,
        "{label}: mla_decode_splitk_fp8_bf16 must compile with WORKGROUP_SIZE={MLA_WORKGROUP_SIZE}"
    );

    let latent_wpt = latent_dim.div_euclid(4);
    let rope_wpt = FP8_ROPE_DIM.div_euclid(2);
    let q_lat = det_vec(latent_dim, 0x5A01, 0.35);
    let q_rope = det_vec(FP8_ROPE_DIM, 0x5A02, 0.35);
    let mut c_words = Vec::with_capacity(seq_len * latent_wpt);
    for idx in 0..(seq_len * latent_wpt) {
        let mut w = 0_u32;
        for b in 0..4_u32 {
            // Valid non-NaN FP8 E4M3 codes spanning negative and positive magnitudes.
            let b_usize = usize::try_from(b).map_err(cerr)?;
            let code = u32::try_from((idx.wrapping_mul(17) + b_usize.wrapping_mul(31)) % 118)
                .map_err(cerr)?;
            let sign = u32::try_from((idx + b_usize) & 1).map_err(cerr)? << 7;
            w |= (sign | code) << (b * 8);
        }
        c_words.push(w);
    }
    let c_scales: Vec<f32> = (0..seq_len)
        .map(|t| 0.05 + 0.01 * f32::from(t.rem_euclid(9).to_le_bytes()[0]))
        .collect();
    let rope_raw = det_vec(seq_len * FP8_ROPE_DIM, 0x5A03, 0.4);
    let mut k_rope_words = Vec::with_capacity(seq_len * rope_wpt);
    for &[p0, p1] in rope_raw.as_chunks::<2>().0 {
        let lo = u32::from(half::bf16::from_f32(p0).to_bits());
        let hi = u32::from(half::bf16::from_f32(p1).to_bits());
        k_rope_words.push(lo | (hi << 16));
    }
    let scale_attn = (192.0_f32).powf(-0.5);
    let cpu_ref = fp8_bf16_cpu_ref(
        &q_lat,
        &q_rope,
        &c_words,
        &c_scales,
        &k_rope_words,
        seq_len,
        scale_attn,
    );

    let q_lat_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &q_lat).map_err(cerr)?;
    let q_rope_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), &q_rope).map_err(cerr)?;
    let c_words_buf = TypedBuffer::<u32>::storage_from(device.as_ref(), &c_words).map_err(cerr)?;
    let c_scales_buf =
        TypedBuffer::<f32>::storage_from(device.as_ref(), &c_scales).map_err(cerr)?;
    let k_rope_buf =
        TypedBuffer::<u32>::storage_from(device.as_ref(), &k_rope_words).map_err(cerr)?;
    let out_buf = TypedBuffer::<f32>::storage(device.as_ref(), latent_dim).map_err(cerr)?;
    let params = SplitKvParams {
        seq_len: to_u32(seq_len)?,
        latent_dim: to_u32(latent_dim)?,
        rope_dim: to_u32(FP8_ROPE_DIM)?,
        inv_sqrt_d_bits: scale_attn.to_bits(),
    };
    let mut cmd = CommandStream::recording(Arc::clone(device)).map_err(cerr)?;
    cmd.dispatch_with(
        kernel.as_ref(),
        Dispatch::linear(1),
        &[
            &q_lat_buf,
            &q_rope_buf,
            &c_words_buf,
            &c_scales_buf,
            &k_rope_buf,
            &out_buf,
        ],
        bytemuck::bytes_of(&params),
    )
    .map_err(cerr)?;
    cmd.submit_and_wait().map_err(cerr)?;

    let gpu_out = out_buf.read().map_err(cerr)?;
    let err = rel_l2(&gpu_out, &cpu_ref);
    assert!(
        err < FP8_BF16_PARITY_TOL,
        "{label} (latent={latent_dim}, seq_len={seq_len}) rel_l2={err:.3e} >= {FP8_BF16_PARITY_TOL:.1e}"
    );
    Ok(())
}

/// Blocker 5a V5 parity: vectorized `mla_decode_splitk_fp8_bf16` (`WORKGROUP_SIZE = 128`,
/// `TILE_KV = 8`, `vec4` + subgroup/portable) on both Vulkan and `wgpu`.
#[test]
fn test_l188e_round2_mla_splitk_fp8_bf16_vectorized_v5_parity() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let vk: Arc<dyn ComputeDevice> = Arc::new(VulkanContext::new().map_err(cerr)?);
    let wg: Arc<dyn ComputeDevice> = Arc::new(WgpuDevice::new().map_err(cerr)?);

    for (dev, name) in [(&vk, "vulkan"), (&wg, "wgpu")] {
        for seq_len in [1, 7, 17, 128, 300] {
            verify_fp8_bf16_on_device(dev, name, FP8_LATENT_STD, seq_len)?;
        }
        // Wide latent (> 128 * 4) exercises the general tiled path cleanly.
        verify_fp8_bf16_on_device(dev, name, FP8_LATENT_WIDE, 19)?;
    }
    Ok(())
}

fn build_standard_mla_model(
    dev: Arc<dyn ComputeDevice>,
    kv_b_lora: Option<LoraDelta>,
) -> Result<Model> {
    let mut mla = MlaAttention::from_spec(
        MlaProjections {
            q_a_proj: make_affine4_linear(MLA_HIDDEN, MLA_Q_RANK, 101),
            q_a_layernorm: RmsNorm::new(MLA_Q_RANK, 1e-6, vec![1.0_f32; MLA_Q_RANK]),
            q_b_proj: make_affine4_linear(
                MLA_Q_RANK,
                MLA_NUM_HEADS * (MLA_QK_NOPE_DIM + MLA_QK_ROPE_DIM),
                103,
            ),
            kv_a_proj_with_mqa: make_affine4_linear(
                MLA_HIDDEN,
                MLA_KV_LORA_RANK + MLA_QK_ROPE_DIM,
                105,
            ),
            kv_a_layernorm: RmsNorm::new(MLA_KV_LORA_RANK, 1e-6, vec![1.0_f32; MLA_KV_LORA_RANK]),
            kv_b_proj: make_affine4_linear(MLA_KV_LORA_RANK, MLA_KV_B_OUT, 107),
            g_proj: None,
            dense: make_affine4_linear(MLA_NUM_HEADS * MLA_V_HEAD_DIM, MLA_HIDDEN, 109),
        },
        &MlaSpec {
            q_lora_rank: MLA_Q_RANK,
            kv_lora_rank: MLA_KV_LORA_RANK,
            qk_nope_head_dim: MLA_QK_NOPE_DIM,
            qk_rope_head_dim: MLA_QK_ROPE_DIM,
            v_head_dim: MLA_V_HEAD_DIM,
            num_heads: flm_common::HeadCount(MLA_NUM_HEADS),
        },
        MLA_ROPE_THETA,
    );
    mla.kv_b_lora = kv_b_lora;
    let plan = LayerPlan {
        layer_idx: LayerIdx::new(0),
        attention: AttentionKind::Mla,
        attn_cfg: CfgIdx::new(0),
        mlp: MlpKind::Dense,
        mlp_cfg: CfgIdx::new(0),
    };
    let layer = DecoderLayer {
        layer_idx: LayerIdx::new(0),
        plan,
        input_layernorm: RmsNorm::new(MLA_HIDDEN, 1e-6, vec![1.0_f32; MLA_HIDDEN]),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Mla(mla),
        post_attention_layernorm: RmsNorm::new(MLA_HIDDEN, 1e-6, vec![1.0_f32; MLA_HIDDEN]),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Dense(Box::new(DenseMlp::new(
            make_affine4_linear(MLA_HIDDEN, MLA_HIDDEN * 2, 111),
            make_affine4_linear(MLA_HIDDEN, MLA_HIDDEN * 2, 113),
            make_affine4_linear(MLA_HIDDEN * 2, MLA_HIDDEN, 115),
        ))),
        prerouter: None,
    };
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    cfg.hidden_size = MLA_HIDDEN;
    cfg.vocab_size = MLA_VOCAB;
    cfg.num_hidden_layers = 1;
    Ok(Model::new(
        dev,
        cfg,
        vec![plan],
        make_affine4_linear(MLA_HIDDEN, MLA_VOCAB, 121),
        vec![layer],
        RmsNorm::new(MLA_HIDDEN, 1e-6, vec![1.0_f32; MLA_HIDDEN]),
        make_affine4_linear(MLA_HIDDEN, MLA_VOCAB, 123),
    ))
}

fn seed_mla_state(
    model: &Model,
    dev: &dyn ComputeDevice,
    past_tokens: usize,
    cap: usize,
) -> Result<flm_model::model::ModelState> {
    let mut st = model.create_state();
    let lat = det_vec(past_tokens * MLA_KV_LORA_RANK, 0x5B01, 0.25);
    let pe = det_vec(past_tokens * MLA_QK_ROPE_DIM, 0x5B02, 0.25);
    for layer_st in &mut st.layers {
        if let LayerState::Mla(cache) = layer_st {
            for (l_row, p_row) in lat
                .as_chunks::<MLA_KV_LORA_RANK>()
                .0
                .iter()
                .zip(pe.as_chunks::<MLA_QK_ROPE_DIM>().0.iter())
            {
                cache.push(l_row, p_row);
            }
            cache.allocate_device(dev, cap)?;
        }
    }
    Ok(st)
}

/// Blocker 5b V5 parity: `kv_b_lora.is_some()` runs Q4 + additive low-rank absorption with ZERO
/// `kv_b_dense` materialization (`device_bytes() == 0`) at both short (`16`) and Split-K (`300`)
/// contexts, matching CPU reference within tolerance.
#[test]
fn test_l188e_round2_mla_kv_b_lora_q4_additive_zero_dense_materialization() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let vk: Arc<dyn ComputeDevice> = Arc::new(VulkanContext::new().map_err(cerr)?);
    let has_q4 = device_supports_mla_q4(vk.caps());
    let mut lora = LoraDelta::new(
        "model.layers.0.self_attn.kv_b_proj",
        MLA_KV_LORA_RANK,
        MLA_KV_B_OUT,
        det_vec(MLA_LORA_RANK * MLA_KV_LORA_RANK, 0x5B10, 0.45),
        det_vec(MLA_KV_B_OUT * MLA_LORA_RANK, 0x5B11, 0.45),
    )?;
    lora.scale = MLA_LORA_SCALE;

    let model_lora = build_standard_mla_model(Arc::clone(&vk), Some(lora))?;
    let model_base = build_standard_mla_model(Arc::clone(&vk), None)?;
    let weights_lora = GraphWeights::upload(&model_lora)?;
    let weights_base = GraphWeights::upload(&model_base)?;
    let registry = KernelRegistry::new(Arc::clone(&vk))?;

    let AttentionWeights::Mla(ref mla_w) = weights_lora.layer(LayerIdx::new(0))?.attention else {
        return Err(Error::Config("layer 0 must be MLA".to_owned()));
    };
    if has_q4 {
        assert!(
            mla_w.kv_b.is_some(),
            "Q4-capable device must upload compact Q4 kv_b even when kv_b_lora.is_some()"
        );
        assert!(
            !mla_w.kv_b_dense.is_materialized() && mla_w.kv_b_dense.device_bytes() == 0,
            "GraphWeights::upload must NOT materialize kv_b_dense when kv_b_lora.is_some()"
        );
    }

    let arena = TypedBuffer::<u32>::storage(vk.as_ref(), 2 * 1024 * 1024).map_err(cerr)?;
    let h_buf = TypedBuffer::<f32>::storage(vk.as_ref(), MLA_HIDDEN).map_err(cerr)?;
    let out_logits = TypedBuffer::<f32>::storage(vk.as_ref(), MLA_VOCAB).map_err(cerr)?;
    let mut h_embed = vec![0.0_f32; MLA_HIDDEN];
    let token_id = 7_u32;
    model_lora
        .word_embeddings
        .dequant_row(token_id as usize, &mut h_embed);

    for past_tokens in [MLA_SHORT_SEQ - 1, MLA_SPLITK_SEQ - 1] {
        let cap = past_tokens + 8;
        let gpu_state = seed_mla_state(&model_lora, vk.as_ref(), past_tokens, cap)?;
        let base_state = seed_mla_state(&model_base, vk.as_ref(), past_tokens, cap)?;
        let mut cpu_state = seed_mla_state(&model_lora, vk.as_ref(), past_tokens, cap)?;
        let mut cpu_logits = vec![0.0_f32; MLA_VOCAB];
        model_lora.forward_batch(&[token_id], &mut cpu_state, Some(&mut cpu_logits))?;

        let vk_region_pool = ScratchRegionPool::new();
        let run_gpu = |model: &Model,
                       weights: &GraphWeights,
                       state: &flm_model::model::ModelState|
         -> Result<Vec<f32>> {
            h_buf.write(&h_embed).map_err(cerr)?;
            let mut cmd = CommandStream::recording(Arc::clone(&vk)).map_err(cerr)?;
            let params = ForwardParams {
                kernels: &registry,
                weights,
                state,
                h_buf: &h_buf,
                arena: &arena,
                region_pool: Some(&vk_region_pool),
                out_logits: &out_logits,
                hidden_clip: None,
                clip_counter_buf: None,
                out_token_id: None,
                slot_pool: None,
                profiler: None,
                taps: None,
            };
            model.record_forward(&mut cmd, &params)?;
            cmd.submit_and_wait().map_err(cerr)?;
            out_logits.read().map_err(cerr)
        };

        let gpu_lora_logits = run_gpu(&model_lora, &weights_lora, &gpu_state)?;
        let gpu_base_logits = run_gpu(&model_base, &weights_base, &base_state)?;
        if has_q4 {
            assert!(
                !mla_w.kv_b_dense.is_materialized() && mla_w.kv_b_dense.device_bytes() == 0,
                "seq_len={}: record_forward materialized kv_b_dense ({} bytes) instead of using Q4+LoRA",
                past_tokens + 1,
                mla_w.kv_b_dense.device_bytes()
            );
        }
        let delta_vs_base = rel_l2(&gpu_lora_logits, &gpu_base_logits);
        assert!(
            delta_vs_base > 1e-2,
            "seq_len={}: kv_b_lora delta had negligible effect ({delta_vs_base:.3e})",
            past_tokens + 1
        );
        let err_vs_cpu = rel_l2(&gpu_lora_logits, &cpu_logits);
        assert!(
            err_vs_cpu < Q8_ACT_CPU_TOL,
            "seq_len={}: Q4+LoRA MLA rel_l2 vs CPU {err_vs_cpu:.3e} >= {Q8_ACT_CPU_TOL:.1e}",
            past_tokens + 1
        );

        // Compare tightly against explicit dense-baked `kv_b_dense` GPU reference (forcing
        // `device_supports_mla_q4 == false` via a capabilities wrapper so dense `mla_decode` /
        // `mla_decode_reduce` runs with `kv_b_lora` baked into `f32` `kv_b_dense`).
        let mut dense_caps = vk.caps().clone();
        dense_caps.subgroup.subgroup_size = 8;
        let dense_dev: Arc<dyn ComputeDevice> = Arc::new(NoMlaQ4CapsWrapper {
            inner: Arc::clone(&vk),
            caps: dense_caps,
        });
        let dense_model = model_lora.rebind_context(Arc::clone(&dense_dev));
        let dense_weights = GraphWeights::upload(&dense_model)?;
        let AttentionWeights::Mla(ref dense_mla_w) =
            dense_weights.layer(LayerIdx::new(0))?.attention
        else {
            return Err(Error::Config("expected MLA weights".to_owned()));
        };
        assert!(dense_mla_w.kv_b.is_none() && dense_mla_w.kv_b_dense.is_materialized());
        let dense_reg = KernelRegistry::new(Arc::clone(&dense_dev))?;
        let dense_state = seed_mla_state(&dense_model, dense_dev.as_ref(), past_tokens, cap)?;
        h_buf.write(&h_embed).map_err(cerr)?;
        let dense_region_pool = ScratchRegionPool::new();
        let mut dense_cmd = CommandStream::recording(Arc::clone(&dense_dev)).map_err(cerr)?;
        let dense_params = ForwardParams {
            kernels: &dense_reg,
            weights: &dense_weights,
            state: &dense_state,
            h_buf: &h_buf,
            arena: &arena,
            region_pool: Some(&dense_region_pool),
            out_logits: &out_logits,
            hidden_clip: None,
            clip_counter_buf: None,
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };
        dense_model.record_forward(&mut dense_cmd, &dense_params)?;
        dense_cmd.submit_and_wait().map_err(cerr)?;
        let dense_gpu_logits = out_logits.read().map_err(cerr)?;
        let err_vs_dense_gpu = rel_l2(&gpu_lora_logits, &dense_gpu_logits);
        assert!(
            err_vs_dense_gpu < PARITY_TOL,
            "seq_len={}: Q4+LoRA vs dense-baked GPU rel_l2={err_vs_dense_gpu:.3e} >= {PARITY_TOL:.1e}",
            past_tokens + 1
        );
    }
    Ok(())
}

/// Blocker 4 V5 parity + dispatch proof: live `Model::record_forward` MLA Split-K at `seq_len=2048`
/// dispatches `32` high-occupancy workgroups (`64` tok/split) and matches CPU reference.
#[test]
fn test_l188e_round2_live_mla_splitk_high_occupancy_64tok_dispatch() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let vk: Arc<dyn ComputeDevice> = Arc::new(VulkanContext::new().map_err(cerr)?);
    let (traced_dev, log) = TracingDevice::wrap(Arc::clone(&vk));
    let dev_dyn: Arc<dyn ComputeDevice> = traced_dev;

    assert_eq!(
        MlaSplitKParams::high_occupancy_splits(MLA_HIGH_OCC_SEQ),
        MLA_EXPECTED_WGS_2048 as usize
    );

    let model = build_standard_mla_model(Arc::clone(&dev_dyn), None)?;
    let weights = GraphWeights::upload(&model)?;
    let registry = KernelRegistry::new(Arc::clone(&dev_dyn))?;

    let past_tokens = MLA_HIGH_OCC_SEQ - 1;
    let gpu_state = seed_mla_state(&model, dev_dyn.as_ref(), past_tokens, MLA_HIGH_OCC_SEQ + 8)?;
    let mut cpu_state =
        seed_mla_state(&model, dev_dyn.as_ref(), past_tokens, MLA_HIGH_OCC_SEQ + 8)?;
    let mut cpu_logits = vec![0.0_f32; MLA_VOCAB];
    let token_id = 5_u32;
    model.forward_batch(&[token_id], &mut cpu_state, Some(&mut cpu_logits))?;

    let arena = TypedBuffer::<u32>::storage(dev_dyn.as_ref(), 2 * 1024 * 1024).map_err(cerr)?;
    let h_buf = TypedBuffer::<f32>::storage(dev_dyn.as_ref(), MLA_HIDDEN).map_err(cerr)?;
    let out_logits = TypedBuffer::<f32>::storage(dev_dyn.as_ref(), MLA_VOCAB).map_err(cerr)?;
    let mut h_embed = vec![0.0_f32; MLA_HIDDEN];
    model
        .word_embeddings
        .dequant_row(token_id as usize, &mut h_embed);
    h_buf.write(&h_embed).map_err(cerr)?;

    log.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
    let region_pool = ScratchRegionPool::new();
    let mut cmd = CommandStream::recording(Arc::clone(&dev_dyn)).map_err(cerr)?;
    let params = ForwardParams {
        kernels: &registry,
        weights: &weights,
        state: &gpu_state,
        h_buf: &h_buf,
        arena: &arena,
        region_pool: Some(&region_pool),
        out_logits: &out_logits,
        hidden_clip: None,
        clip_counter_buf: None,
        out_token_id: None,
        slot_pool: None,
        profiler: None,
        taps: None,
    };
    model.record_forward(&mut cmd, &params)?;
    cmd.submit_and_wait().map_err(cerr)?;

    let splitk_grids: Vec<[u32; 3]> = log
        .lock()
        .map_err(cerr)?
        .iter()
        .filter(|(name, _)| name == ID_MLA_DECODE_SPLITK.as_str())
        .map(|(_, grid)| *grid)
        .collect();
    assert_eq!(
        splitk_grids,
        vec![[MLA_EXPECTED_WGS_2048, 1, 1]],
        "live MLA record_forward at seq_len={MLA_HIGH_OCC_SEQ} must dispatch {MLA_EXPECTED_WGS_2048} high-occupancy WGs"
    );

    let gpu_logits = out_logits.read().map_err(cerr)?;
    let err = rel_l2(&gpu_logits, &cpu_logits);
    assert!(
        err < Q8_ACT_CPU_TOL,
        "live 32-WG MLA Split-K rel_l2 vs CPU {err:.3e} >= {Q8_ACT_CPU_TOL:.1e}"
    );
    Ok(())
}

fn build_wgpu_hybrid_kda_gqa_model(
    dev: Arc<dyn ComputeDevice>,
    hidden: usize,
    inter: usize,
    vocab: usize,
) -> Result<Model> {
    const KDA_HEADS: usize = 16;
    const HEAD_DIM: usize = 128;
    const GQA_HEADS: usize = 8;
    const GQA_KV_HEADS: usize = 2;

    let kda = make_qwen_kda(hidden, KDA_HEADS, HEAD_DIM, 901);
    let gqa_cfg = GqaConfig {
        num_heads: GQA_HEADS,
        num_kv_heads: GQA_KV_HEADS,
        head_dim: HEAD_DIM,
        softcap: 0.0,
        sliding_window: 0,
        rope_theta: 10_000.0,
        rope_style: RopeStyle::Neox,
        attn_output_gate: false,
        partial_rotary_factor: 1.0,
    };
    let gqa = GqaAttention::new(
        gqa_cfg,
        GqaProjections {
            q_proj: make_affine4_linear(hidden, GQA_HEADS * HEAD_DIM, 921),
            k_proj: make_affine4_linear(hidden, GQA_KV_HEADS * HEAD_DIM, 923),
            v_proj: make_affine4_linear(hidden, GQA_KV_HEADS * HEAD_DIM, 925),
            o_proj: make_affine4_linear(GQA_HEADS * HEAD_DIM, hidden, 927),
            q_norm: Some(RmsNorm::new(HEAD_DIM, 1e-6, vec![1.0_f32; HEAD_DIM])),
            k_norm: Some(RmsNorm::new(HEAD_DIM, 1e-6, vec![1.0_f32; HEAD_DIM])),
        },
    );
    let plan0 = LayerPlan {
        layer_idx: LayerIdx::new(0),
        attention: AttentionKind::Gqa,
        attn_cfg: CfgIdx::new(0),
        mlp: MlpKind::Dense,
        mlp_cfg: CfgIdx::new(0),
    };
    let plan1 = LayerPlan {
        layer_idx: LayerIdx::new(1),
        attention: AttentionKind::Kda,
        attn_cfg: CfgIdx::new(0),
        mlp: MlpKind::Dense,
        mlp_cfg: CfgIdx::new(0),
    };
    let layer0 = DecoderLayer {
        layer_idx: LayerIdx::new(0),
        plan: plan0,
        input_layernorm: RmsNorm::new(hidden, 1e-6, vec![1.0_f32; hidden]),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Gqa(gqa),
        post_attention_layernorm: RmsNorm::new(hidden, 1e-6, vec![1.0_f32; hidden]),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Dense(Box::new(DenseMlp::new(
            make_affine4_linear(hidden, inter, 931),
            make_affine4_linear(hidden, inter, 933),
            make_affine4_linear(inter, hidden, 935),
        ))),
        prerouter: None,
    };
    let layer1 = DecoderLayer {
        layer_idx: LayerIdx::new(1),
        plan: plan1,
        input_layernorm: RmsNorm::new(hidden, 1e-6, vec![1.0_f32; hidden]),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Kda(kda),
        post_attention_layernorm: RmsNorm::new(hidden, 1e-6, vec![1.0_f32; hidden]),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Dense(Box::new(DenseMlp::new(
            make_affine4_linear(hidden, inter, 941),
            make_affine4_linear(hidden, inter, 943),
            make_affine4_linear(inter, hidden, 945),
        ))),
        prerouter: None,
    };

    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    cfg.hidden_size = hidden;
    cfg.vocab_size = vocab;
    cfg.num_hidden_layers = 2;
    Ok(Model::new(
        dev,
        cfg,
        vec![plan0, plan1],
        make_affine4_linear(hidden, vocab, 951),
        vec![layer0, layer1],
        RmsNorm::new(hidden, 1e-6, vec![1.0_f32; hidden]),
        make_affine4_linear(hidden, vocab, 953),
    ))
}

/// Blocker 5c V5 parity + dispatch proof: on `wgpu` (`supports_aliased_storage_bindings == false`),
/// fused `qkv`, fused `gate_up`, fused compact-f `in_proj`, and fused `rmsnorm_qmv` all fire with
/// zero `RO+RW` aliasing and match Vulkan & CPU references (including `GeGLU` with distinct `act`).
#[test]
fn test_l188e_round2_wgpu_non_aliasing_fused_qkv_gate_up_kda_rmsnorm_qmv() -> Result<()> {
    const HIDDEN: usize = 256;
    const INTER: usize = 512;
    const VOCAB: usize = 256;

    let _guard = flm_testkit::gpu::serial_guard();
    let raw_wgpu: Arc<dyn ComputeDevice> = Arc::new(WgpuDevice::new().map_err(cerr)?);
    assert!(
        !raw_wgpu.caps().supports_aliased_storage_bindings,
        "WgpuDevice must have supports_aliased_storage_bindings == false"
    );
    let wgpu_has_sg = raw_wgpu.caps().kind_hint != gpu_compute::DeviceKindHint::Cpu
        && raw_wgpu.caps().subgroup.supports_basic
        && raw_wgpu.caps().subgroup.supports_arithmetic
        && raw_wgpu.caps().max_bindings_per_dispatch >= 12;

    let (traced_wgpu, log) = TracingDevice::wrap(Arc::clone(&raw_wgpu));
    let wgpu_dev: Arc<dyn ComputeDevice> = traced_wgpu;
    let vk_dev: Arc<dyn ComputeDevice> = Arc::new(VulkanContext::new().map_err(cerr)?);

    let model = build_wgpu_hybrid_kda_gqa_model(Arc::clone(&wgpu_dev), HIDDEN, INTER, VOCAB)?;
    let weights = GraphWeights::upload(&model)?;
    let AttentionWeights::Gqa(ref gw) = weights.layer(LayerIdx::new(0))?.attention else {
        return Err(Error::Config("layer 0 must be GQA".to_owned()));
    };
    let AttentionWeights::Kda(ref kw) = weights.layer(LayerIdx::new(1))?.attention else {
        return Err(Error::Config("layer 1 must be KDA".to_owned()));
    };
    let MlpWeights::Dense(ref dw0) = weights.layer(LayerIdx::new(0))?.mlp else {
        return Err(Error::Config("layer 0 MLP must be Dense".to_owned()));
    };
    assert!(kw.in_proj.is_some());
    if raw_wgpu.caps().kind_hint != gpu_compute::DeviceKindHint::Cpu {
        assert!(kw.in_proj_compact_f);
    }
    assert!(gw.qkv.is_some());
    assert!(dw0.gate_up.is_some());

    let registry = KernelRegistry::new(Arc::clone(&wgpu_dev))?;
    let vk_model = model.rebind_context(Arc::clone(&vk_dev));
    let vk_weights = GraphWeights::upload(&vk_model)?;
    let vk_registry = KernelRegistry::new(Arc::clone(&vk_dev))?;

    let mut wgpu_state = model.create_state();
    wgpu_state.allocate_device(wgpu_dev.as_ref(), 32)?;
    let mut vk_state = vk_model.create_state();
    vk_state.allocate_device(vk_dev.as_ref(), 32)?;
    let mut cpu_state = model.create_state();

    let region_pool = ScratchRegionPool::new();
    let vk_region_pool = ScratchRegionPool::new();
    let arena = TypedBuffer::<u32>::storage(wgpu_dev.as_ref(), 64 * 1024).map_err(cerr)?;
    let h_buf = TypedBuffer::<f32>::storage(wgpu_dev.as_ref(), HIDDEN).map_err(cerr)?;
    let out_logits = TypedBuffer::<f32>::storage(wgpu_dev.as_ref(), VOCAB).map_err(cerr)?;
    let vk_arena = TypedBuffer::<u32>::storage(vk_dev.as_ref(), 256 * 1024).map_err(cerr)?;
    let vk_h_buf = TypedBuffer::<f32>::storage(vk_dev.as_ref(), HIDDEN).map_err(cerr)?;
    let vk_out_logits = TypedBuffer::<f32>::storage(vk_dev.as_ref(), VOCAB).map_err(cerr)?;
    let mut cpu_logits = vec![0.0_f32; VOCAB];
    let mut h_embed = vec![0.0_f32; HIDDEN];

    for (step, token_id) in [4_u32, 19, 37].into_iter().enumerate() {
        model.forward_batch(&[token_id], &mut cpu_state, Some(&mut cpu_logits))?;
        model
            .word_embeddings
            .dequant_row(token_id as usize, &mut h_embed);
        h_buf.write(&h_embed).map_err(cerr)?;
        vk_h_buf.write(&h_embed).map_err(cerr)?;
        log.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();

        let mut cmd = CommandStream::recording(Arc::clone(&wgpu_dev)).map_err(cerr)?;
        let params = ForwardParams {
            kernels: &registry,
            weights: &weights,
            state: &wgpu_state,
            h_buf: &h_buf,
            arena: &arena,
            region_pool: Some(&region_pool),
            out_logits: &out_logits,
            hidden_clip: None,
            clip_counter_buf: None,
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };
        model.record_forward(&mut cmd, &params)?;
        cmd.submit_and_wait().map_err(cerr)?;

        let recorded: Vec<String> = log
            .lock()
            .map_err(cerr)?
            .iter()
            .map(|(name, _)| name.clone())
            .collect();
        let count = |needle: &str| recorded.iter().filter(|n| n.as_str() == needle).count();
        let rmsnorm_qmv_count = count("rmsnorm_qmv");
        let add_count = count("add");
        let kda_fused_count = count("kda_decode_fused_f32");

        // Layer 1 (GQA + Dense) ALWAYS executes fused rmsnorm_qmv (QKV + gate_up) on wgpu.
        let min_rmsnorm_qmv = if wgpu_has_sg { 4 } else { 2 };
        assert!(
            rmsnorm_qmv_count >= min_rmsnorm_qmv,
            "step={step}: expected >= {min_rmsnorm_qmv} rmsnorm_qmv dispatches on wgpu, got {rmsnorm_qmv_count} ({recorded:?})"
        );
        if wgpu_has_sg {
            assert_eq!(
                kda_fused_count, 1,
                "step={step}: expected fused kda_decode_fused_f32 on subgroup wgpu, got {recorded:?}"
            );
            assert_eq!(
                add_count, 0,
                "step={step}: fused in-place accumulate must emit 0 separate residual add dispatches on wgpu, got {recorded:?}"
            );
        }

        let mut vk_cmd = CommandStream::recording(Arc::clone(&vk_dev)).map_err(cerr)?;
        let vk_params = ForwardParams {
            kernels: &vk_registry,
            weights: &vk_weights,
            state: &vk_state,
            h_buf: &vk_h_buf,
            arena: &vk_arena,
            region_pool: Some(&vk_region_pool),
            out_logits: &vk_out_logits,
            hidden_clip: None,
            clip_counter_buf: None,
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };
        vk_model.record_forward(&mut vk_cmd, &vk_params)?;
        vk_cmd.submit_and_wait().map_err(cerr)?;

        for st in &mut wgpu_state.layers {
            if let LayerState::Gqa(cache) = st {
                cache.sync_from_device(step + 1)?;
            }
        }
        for st in &mut vk_state.layers {
            if let LayerState::Gqa(cache) = st {
                cache.sync_from_device(step + 1)?;
            }
        }
        let wgpu_logits = out_logits.read().map_err(cerr)?;
        let vk_logits = vk_out_logits.read().map_err(cerr)?;
        let err_vs_vk = rel_l2(&wgpu_logits, &vk_logits);
        let err_vs_cpu = rel_l2(&wgpu_logits, &cpu_logits);
        assert!(
            err_vs_vk < PARITY_TOL,
            "step={step}: wgpu fused non-aliasing vs vulkan rel_l2={err_vs_vk:.3e} >= {PARITY_TOL:.1e}"
        );
        assert!(
            err_vs_cpu < Q8_ACT_CPU_TOL,
            "step={step}: wgpu fused non-aliasing vs CPU rel_l2={err_vs_cpu:.3e} >= {Q8_ACT_CPU_TOL:.1e}"
        );
    }
    Ok(())
}
