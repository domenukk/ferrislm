// verification-level: V5
//! Tests for L12.G / L13.3 (GPU record paths for GQA module) and L13.4 (device-resident GQA KV cache).
#![cfg(test)]

use std::sync::Arc;

use flm_model::{
    constants::{NIBBLES_PER_U32, QUANT_GROUP_SIZE},
    modules::{
        ProjBindings, QuantProjBindings,
        gqa::{
            GqaAttention, GqaCacheBindings, GqaConfig, GqaKvCache, GqaNormBindings,
            GqaProjBindings, GqaProjections, GqaRecordBindings, GqaRecordKernels, GqaRecordParams,
            GqaScratchBindings,
        },
        linear::QuantLinear,
    },
};
use flm_ops::registry::KernelRegistry;
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, assert_rel_l2};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice,
    vulkan::{Buffer, Context},
};

const TEST_POS: usize = 0;

fn setup_context() -> Option<(Arc<Context>, KernelRegistry)> {
    let ctx = match Context::new() {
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

/// Device buffers of one zero-filled 4-bit projection.
struct QuantTestBuffers {
    w_q: Buffer<u32>,
    scales: Buffer<f32>,
    biases: Buffer<f32>,
}

impl QuantTestBuffers {
    fn alloc(
        ctx: &Context,
        out_features: usize,
        in_features: usize,
    ) -> gpu_compute::vulkan::Result<Self> {
        let total = out_features * in_features;
        Ok(Self {
            w_q: ctx.storage::<u32>(total.div_ceil(NIBBLES_PER_U32))?,
            scales: ctx.storage::<f32>(total.div_ceil(QUANT_GROUP_SIZE))?,
            biases: ctx.storage::<f32>(total.div_ceil(QUANT_GROUP_SIZE))?,
        })
    }

    fn proj(&self) -> ProjBindings<'_> {
        ProjBindings::base(QuantProjBindings::separate_f32(
            &self.w_q,
            &self.scales,
            &self.biases,
        ))
    }
}

struct GqaTestBuffers {
    in_x: Buffer<f32>,
    q_buf: Buffer<f32>,
    k_buf: Buffer<f32>,
    v_buf: Buffer<f32>,
    kv_cache: Buffer<f32>,
    attn_out_buf: Buffer<f32>,
    out_y: Buffer<f32>,
    q: QuantTestBuffers,
    k: QuantTestBuffers,
    v: QuantTestBuffers,
    o: QuantTestBuffers,
    max_seq_len: usize,
    kv_dim: usize,
}

impl GqaTestBuffers {
    fn new(
        ctx: &Context,
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
    ) -> gpu_compute::vulkan::Result<Self> {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        Ok(Self {
            in_x: ctx.storage::<f32>(hidden_size)?,
            q_buf: ctx.storage::<f32>(q_dim)?,
            k_buf: ctx.storage::<f32>(kv_dim)?,
            v_buf: ctx.storage::<f32>(kv_dim)?,
            kv_cache: ctx.storage::<f32>(max_seq_len * kv_dim * 2)?,
            attn_out_buf: ctx.storage::<f32>(q_dim)?,
            out_y: ctx.storage::<f32>(hidden_size)?,
            q: QuantTestBuffers::alloc(ctx, q_dim, hidden_size)?,
            k: QuantTestBuffers::alloc(ctx, kv_dim, hidden_size)?,
            v: QuantTestBuffers::alloc(ctx, kv_dim, hidden_size)?,
            o: QuantTestBuffers::alloc(ctx, hidden_size, q_dim)?,
            max_seq_len,
            kv_dim,
        })
    }

    /// Bindings over these buffers with no `LoRA` deltas and no head norms.
    fn bindings<'a>(
        &'a self,
        k_slice: &'a dyn Binding,
        v_slice: &'a dyn Binding,
    ) -> GqaRecordBindings<'a> {
        GqaRecordBindings {
            in_x: &self.in_x,
            out_y: &self.out_y,
            proj: GqaProjBindings {
                q: self.q.proj(),
                k: self.k.proj(),
                v: self.v.proj(),
                o: self.o.proj(),
            },
            scratch: GqaScratchBindings {
                q: &self.q_buf,
                k: &self.k_buf,
                v: &self.v_buf,
                attn_out: &self.attn_out_buf,
            },
            cache: GqaCacheBindings {
                kv_cache: &self.kv_cache,
                k_slice,
                v_slice,
            },
            norm: GqaNormBindings::default(),
            lora_scratch: None,
        }
    }
}

fn create_gqa_for_test(
    hidden_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> GqaAttention {
    let cfg = GqaConfig {
        num_heads,
        num_kv_heads,
        head_dim,
        softcap: 0.0,
        sliding_window: 0,
        rope_theta: 10000.0,
        rope_style: flm_common::spec::RopeStyle::Interleaved,
        attn_output_gate: false,
        partial_rotary_factor: 1.0,
    };
    let p = GqaProjections {
        q_proj: QuantLinear::zeros(hidden_size, num_heads * head_dim),
        k_proj: QuantLinear::zeros(hidden_size, num_kv_heads * head_dim),
        v_proj: QuantLinear::zeros(hidden_size, num_kv_heads * head_dim),
        o_proj: QuantLinear::zeros(num_heads * head_dim, hidden_size),
        q_norm: None,
        k_norm: None,
    };
    GqaAttention::new(cfg, p)
}

#[test]
fn test_gqa_attention_record_into_command_list_l12_g() {
    let Some((ctx, reg)) = setup_context() else {
        return;
    };
    let (hidden_size, num_heads, num_kv_heads, head_dim, max_seq_len) = (512, 4, 2, 64, 16);
    let gqa = create_gqa_for_test(hidden_size, num_heads, num_kv_heads, head_dim);
    let bufs = GqaTestBuffers::new(
        &ctx,
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        max_seq_len,
    )
    .expect("gqa test buffers");
    let k_slice = bufs
        .kv_cache
        .try_slice(0..bufs.max_seq_len * bufs.kv_dim)
        .expect("k_slice");
    let v_slice = bufs
        .kv_cache
        .try_slice(bufs.max_seq_len * bufs.kv_dim..2 * bufs.max_seq_len * bufs.kv_dim)
        .expect("v_slice");

    let bindings = bufs.bindings(&k_slice, &v_slice);

    let kernels = GqaRecordKernels::from_registry(&reg, flm_common::spec::RopeStyle::Interleaved);

    let in_x_data = vec![0.2f32; hidden_size];
    bufs.in_x.write(&in_x_data).expect("write in_x");

    let device_cmd: Arc<dyn ComputeDevice> = ctx;
    let mut cmd = CommandStream::recording(device_cmd).expect("command list");
    gqa.record(
        &mut cmd,
        &kernels,
        &bindings,
        GqaRecordParams {
            pos: TEST_POS,
            seq_len: 1,
            max_seq_len: bufs.max_seq_len,
            cache_precision: None,
        },
    )
    .expect("record gqa");
    cmd.submit_and_wait().expect("submit and wait gqa");

    let mut gpu_out = vec![0.0f32; hidden_size];
    bufs.out_y.read_into(&mut gpu_out).expect("read out_y");
    let mut cpu_cache = GqaKvCache::new(num_kv_heads, head_dim);
    let mut cpu_out = vec![0.0f32; hidden_size];
    gqa.forward(&in_x_data, TEST_POS, &mut cpu_cache, &mut cpu_out);
    assert_rel_l2(&gpu_out, &cpu_out, TOL_CPU_GPU_F32);
    assert_eq!(cpu_cache.len(), 1);
}

#[test]
fn test_gqa_kv_cache_device_allocation_l12_g() {
    let Some((ctx, _reg)) = setup_context() else {
        return;
    };
    let (num_kv_heads, head_dim, max_seq_len) = (4, 64, 32);
    let stride = num_kv_heads * head_dim;

    let mut cache = GqaKvCache::new(num_kv_heads, head_dim);
    cache
        .allocate_device(ctx.as_ref(), max_seq_len)
        .expect("allocate_device");
    assert!(cache.device_buffer().is_some());
    assert_eq!(
        cache.device_buffer().unwrap().len(),
        max_seq_len * stride * 2
    );

    let k_token = vec![1.5f32; stride];
    let v_token = vec![2.5f32; stride];
    cache.push(&k_token, &v_token);
    cache.sync_to_device().expect("sync_to_device");

    let mut roundtrip_cache = GqaKvCache::new(num_kv_heads, head_dim);
    roundtrip_cache.device_buffer = cache.device_buffer.clone();
    roundtrip_cache.max_seq_len = max_seq_len;
    roundtrip_cache
        .sync_from_device(1)
        .expect("sync_from_device");
    assert_eq!(roundtrip_cache.len(), 1);
    assert_eq!(roundtrip_cache.k, k_token);
    assert_eq!(roundtrip_cache.v, v_token);
}
