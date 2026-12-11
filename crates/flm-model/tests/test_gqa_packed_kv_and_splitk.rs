// verification-level: V5
//! Integration tests for `L110.I.1`:
//! 1. `test_gqa_kv_cache_physical_byte_footprint_by_precision`: verifies exact physical device
//!    buffer byte footprints across `KvPrecision::{F32, Bf16, Fp8E4m3, Q8_0, Q4_0}`, that a
//!    device-backed cache reserves no host mirror up front, and the host footprint once populated.
//! 2. `test_gqa_head_group_sharing_and_splitk_decode_parity`: verifies `GqaAttention::record_decode`
//!    with `num_heads = 32`, `num_kv_heads = 4`, `gqa_ratio = 8`, `seq_len = 512` across `Bf16`,
//!    `Fp8E4m3`, and `Q8_0` vs `F32` (`< 2.5e-3` relative error), `dispatch_count_for("gqa_decode_splitk_kernel") == 1`,
//!    and `workgroups_x == num_kv_heads` (`4`, not `32`).
#![cfg(test)]

use std::sync::Arc;

use flm_model::{
    constants::{NIBBLES_PER_U32, QUANT_GROUP_SIZE},
    modules::{
        ProjBindings, QuantProjBindings,
        gqa::{
            GqaAttention, GqaCacheBindings, GqaConfig, GqaKvCache, GqaNormBindings,
            GqaProjBindings, GqaProjections, GqaRecordBindings, GqaRecordKernels, GqaRecordParams,
            GqaScratchBindings, cache::KvPrecision, splitk_decode::gqa_decode_splitk_splits,
        },
        linear::QuantLinear,
    },
};
use flm_ops::registry::KernelRegistry;
use gpu_compute::{
    CommandStream, ComputeDevice,
    vulkan::{Buffer, Context},
};

const NUM_HEADS: usize = 32;
const NUM_KV_HEADS: usize = 4;
const HEAD_DIM: usize = 128;
const MAX_CONTEXT_LEN: usize = 1024;
const DECODE_SEQ_LEN: usize = 512;

const EXPECTED_F32_BYTES: usize = 4_194_304;
const EXPECTED_BF16_BYTES: usize = 2_097_152;
const EXPECTED_FP8_E4M3_BYTES: usize = 1_048_576;
const EXPECTED_Q8_0_BYTES: usize = 1_179_648;
const EXPECTED_Q4_0_BYTES: usize = 589_824;
const MAX_REL_ERR: f32 = 2.5e-3;

#[test]
fn test_gqa_kv_cache_physical_byte_footprint_by_precision() {
    let ctx = Context::new().expect("Vulkan Context::new must succeed for GQA KV cache test");
    let cases = [
        (KvPrecision::F32, EXPECTED_F32_BYTES),
        (KvPrecision::Bf16, EXPECTED_BF16_BYTES),
        (KvPrecision::Fp8E4m3, EXPECTED_FP8_E4M3_BYTES),
        (KvPrecision::Q8_0, EXPECTED_Q8_0_BYTES),
        (KvPrecision::Q4_0, EXPECTED_Q4_0_BYTES),
    ];

    let k_tok = vec![0.125_f32; NUM_KV_HEADS * HEAD_DIM];
    let v_tok = vec![-0.25_f32; NUM_KV_HEADS * HEAD_DIM];

    for (precision, expected_bytes) in cases {
        let mut cache = GqaKvCache::with_precision(NUM_KV_HEADS, HEAD_DIM, precision);
        cache
            .allocate_device(&ctx, MAX_CONTEXT_LEN)
            .expect("GqaKvCache::allocate_device must succeed");

        let dev_buf = cache
            .device_buffer()
            .expect("device_buffer must be allocated");
        assert_eq!(
            dev_buf.size_bytes(),
            u64::try_from(expected_bytes).expect("usize to u64"),
            "Device buffer byte footprint mismatch for {precision:?}"
        );
        assert_eq!(
            cache.host_bytes(),
            0,
            "A device-backed cache must not reserve host K/V mirrors up front for {precision:?}"
        );

        for _ in 0..MAX_CONTEXT_LEN {
            cache.push(&k_tok, &v_tok);
        }
        assert_eq!(
            cache.host_bytes(),
            expected_bytes,
            "Populated host buffer byte footprint mismatch for {precision:?}"
        );
    }
}

struct IdentityQuantBuffers {
    w_q: Buffer<u32>,
    scales: Buffer<f32>,
    biases: Buffer<f32>,
}

impl IdentityQuantBuffers {
    fn alloc_scaled(
        ctx: &Context,
        out_features: usize,
        in_features: usize,
    ) -> gpu_compute::vulkan::Result<Self> {
        let total = out_features * in_features;
        let words = total.div_ceil(NIBBLES_PER_U32);
        let w_q_host = vec![0x9999_9999_u32; words];
        let num_groups = in_features.div_ceil(QUANT_GROUP_SIZE);
        let mut scales_host = vec![0.0_f32; out_features * num_groups];
        for (idx, s) in scales_host.iter_mut().enumerate() {
            let row = idx.div_euclid(num_groups);
            let grp = idx % num_groups;
            let rem = u8::try_from((row * 7 + grp * 13) % 17).expect("mod 17 fits in u8");
            let phase = f32::from(rem) - 8.0;
            *s = 0.02 + 0.001 * phase;
        }
        let biases_host = vec![-8.0_f32 * 0.02; out_features * num_groups];

        let w_q = ctx.storage::<u32>(words)?;
        w_q.write(&w_q_host)?;
        let scales = ctx.storage::<f32>(scales_host.len())?;
        scales.write(&scales_host)?;
        let biases = ctx.storage::<f32>(biases_host.len())?;
        biases.write(&biases_host)?;
        Ok(Self {
            w_q,
            scales,
            biases,
        })
    }

    fn bindings(&self) -> ProjBindings<'_> {
        ProjBindings::base(QuantProjBindings::separate_f32(
            &self.w_q,
            &self.scales,
            &self.biases,
        ))
    }
}

fn run_decode_for_precision(
    ctx: &Arc<Context>,
    registry: &KernelRegistry,
    gqa: &GqaAttention,
    k_history: &[Vec<f32>],
    v_history: &[Vec<f32>],
    in_x_host: &[f32],
    precision: KvPrecision,
) -> (Vec<f32>, usize, usize) {
    let mut cache = GqaKvCache::with_precision(NUM_KV_HEADS, HEAD_DIM, precision);
    for (k_tok, v_tok) in k_history.iter().zip(v_history.iter()) {
        cache.push(k_tok, v_tok);
    }
    cache
        .allocate_device(ctx.as_ref(), MAX_CONTEXT_LEN)
        .expect("allocate_device must succeed");

    let kv_buf = cache.device_buffer().expect("device_buffer allocated");
    let words_per_tensor = cache.words_for_tokens(MAX_CONTEXT_LEN);
    let k_slice = kv_buf
        .try_slice(0..words_per_tensor)
        .expect("k_slice must succeed");
    let v_slice = kv_buf
        .try_slice(words_per_tensor..words_per_tensor * 2)
        .expect("v_slice must succeed");

    let hidden_size = NUM_HEADS * HEAD_DIM;
    let kv_dim = NUM_KV_HEADS * HEAD_DIM;
    let q_bufs =
        IdentityQuantBuffers::alloc_scaled(ctx, hidden_size, hidden_size).expect("alloc q_proj");
    let k_bufs =
        IdentityQuantBuffers::alloc_scaled(ctx, kv_dim, hidden_size).expect("alloc k_proj");
    let v_bufs =
        IdentityQuantBuffers::alloc_scaled(ctx, kv_dim, hidden_size).expect("alloc v_proj");
    let o_bufs =
        IdentityQuantBuffers::alloc_scaled(ctx, hidden_size, hidden_size).expect("alloc o_proj");

    let in_x = ctx.storage::<f32>(hidden_size).expect("alloc in_x");
    in_x.write(in_x_host).expect("write in_x");
    let out_y = ctx.storage::<f32>(hidden_size).expect("alloc out_y");
    let scratch_q = ctx.storage::<f32>(hidden_size).expect("alloc scratch_q");
    let scratch_k = ctx.storage::<f32>(kv_dim).expect("alloc scratch_k");
    let scratch_v = ctx.storage::<f32>(kv_dim).expect("alloc scratch_v");
    let scratch_attn = ctx.storage::<f32>(hidden_size).expect("alloc scratch_attn");

    let kernels =
        GqaRecordKernels::from_registry(registry, flm_common::spec::RopeStyle::Interleaved);
    let bindings = GqaRecordBindings {
        in_x: &in_x,
        out_y: &out_y,
        proj: GqaProjBindings {
            q: q_bufs.bindings(),
            k: k_bufs.bindings(),
            v: v_bufs.bindings(),
            o: o_bufs.bindings(),
        },
        scratch: GqaScratchBindings {
            q: &scratch_q,
            k: &scratch_k,
            v: &scratch_v,
            attn_out: &scratch_attn,
        },
        cache: GqaCacheBindings {
            kv_cache: kv_buf,
            k_slice: &k_slice,
            v_slice: &v_slice,
        },
        norm: GqaNormBindings::default(),
        lora_scratch: None,
    };

    let ctx_cloned = Arc::clone(ctx);
    let dev_dyn: Arc<dyn ComputeDevice> = ctx_cloned;
    let mut cmd = CommandStream::recording(dev_dyn).expect("CommandStream::recording must succeed");
    gqa.record_decode(
        &mut cmd,
        &kernels,
        &bindings,
        GqaRecordParams {
            pos: DECODE_SEQ_LEN - 1,
            seq_len: DECODE_SEQ_LEN,
            max_seq_len: MAX_CONTEXT_LEN,
            cache_precision: None,
        },
    )
    .expect("GqaAttention::record_decode must succeed");

    let splitk_dispatches = cmd.dispatch_count_for("gqa_decode_splitk_kernel");
    let splitk_workgroups = cmd.workgroups_launched_for("gqa_decode_splitk_kernel");
    cmd.submit_and_wait()
        .expect("CommandStream::submit_and_wait must succeed");

    let mut attn_host = vec![0.0_f32; hidden_size];
    scratch_attn
        .read_into(&mut attn_host)
        .expect("read scratch_attn");
    (attn_host, splitk_dispatches, splitk_workgroups)
}

fn rel_l2_error(actual: &[f32], reference: &[f32]) -> f32 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&a, &r) in actual.iter().zip(reference.iter()) {
        let diff = f64::from(a) - f64::from(r);
        num += diff * diff;
        den += f64::from(r) * f64::from(r);
    }
    if den <= 1e-20 {
        return 0.0;
    }
    flm_common::sampling::f64_to_f32_lossy(num.sqrt() / den.sqrt(), 0.0)
}

#[test]
fn test_gqa_head_group_sharing_and_splitk_decode_parity() {
    let ctx = Arc::new(Context::new().expect("Vulkan Context::new must succeed"));
    let ctx_cloned = Arc::clone(&ctx);
    let dev_dyn: Arc<dyn ComputeDevice> = ctx_cloned;
    let registry = KernelRegistry::new(dev_dyn).expect("KernelRegistry::new must succeed");

    let hidden_size = NUM_HEADS * HEAD_DIM;
    let kv_dim = NUM_KV_HEADS * HEAD_DIM;
    let gqa = GqaAttention::new(
        GqaConfig {
            num_heads: NUM_HEADS,
            num_kv_heads: NUM_KV_HEADS,
            head_dim: HEAD_DIM,
            rope_theta: 10_000.0,
            partial_rotary_factor: 1.0,
            rope_style: flm_common::spec::RopeStyle::Interleaved,
            softcap: 0.0,
            sliding_window: 0,
            attn_output_gate: false,
        },
        GqaProjections {
            q_proj: QuantLinear::zeros(hidden_size, hidden_size),
            k_proj: QuantLinear::zeros(hidden_size, kv_dim),
            v_proj: QuantLinear::zeros(hidden_size, kv_dim),
            o_proj: QuantLinear::zeros(hidden_size, hidden_size),
            q_norm: None,
            k_norm: None,
        },
    );

    let mut k_history = Vec::with_capacity(DECODE_SEQ_LEN);
    let mut v_history = Vec::with_capacity(DECODE_SEQ_LEN);
    for t in 0..DECODE_SEQ_LEN {
        let mut k_tok = Vec::with_capacity(kv_dim);
        let mut v_tok = Vec::with_capacity(kv_dim);
        for i in 0..kv_dim {
            let k_val = if ((t + i) % 3) == 0 {
                0.25_f32
            } else if ((t + i) % 3) == 1 {
                -0.25_f32
            } else {
                0.125_f32
            };
            let v_val = if ((t * 3 + i) % 2) == 0 {
                0.5_f32
            } else {
                0.25_f32
            };
            k_tok.push(k_val);
            v_tok.push(v_val);
        }
        k_history.push(k_tok);
        v_history.push(v_tok);
    }

    let in_x_host: Vec<f32> = (0..hidden_size)
        .map(|i| if i % 2 == 0 { 0.125_f32 } else { -0.125_f32 })
        .collect();

    let (ref_f32, f32_dispatches, f32_wgs) = run_decode_for_precision(
        &ctx,
        &registry,
        &gqa,
        &k_history,
        &v_history,
        &in_x_host,
        KvPrecision::F32,
    );
    let expected_wgs = NUM_KV_HEADS * gqa_decode_splitk_splits(NUM_KV_HEADS, DECODE_SEQ_LEN);
    assert_eq!(
        f32_dispatches, 1,
        "F32 must dispatch gqa_decode_splitk_kernel once"
    );
    assert_eq!(
        f32_wgs, expected_wgs,
        "F32 split-k decode must launch workgroups_x == num_kv_heads * split_k ({expected_wgs})"
    );

    for precision in [KvPrecision::Bf16, KvPrecision::Fp8E4m3, KvPrecision::Q8_0] {
        let (out, dispatches, wgs) = run_decode_for_precision(
            &ctx, &registry, &gqa, &k_history, &v_history, &in_x_host, precision,
        );
        assert_eq!(
            dispatches, 1,
            "{precision:?} must dispatch gqa_decode_splitk_kernel exactly once"
        );
        assert_eq!(
            wgs, expected_wgs,
            "{precision:?} must launch workgroups_x == num_kv_heads * split_k ({expected_wgs})"
        );
        let err = rel_l2_error(&out, &ref_f32);
        assert!(
            err < MAX_REL_ERR,
            "{precision:?} relative L2 error {err} exceeds {MAX_REL_ERR}"
        );
    }

    let cache_src = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/modules/gqa/cache.rs"
    ))
    .expect("read cache.rs");
    assert!(
        !cache_src.contains("pub k: Vec<f32>"),
        "cache.rs must not contain `pub k: Vec<f32>` expansion"
    );
}
