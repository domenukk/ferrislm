//! 1D convolution, rotary position embedding (`RoPE`), and token sampling parity tests.

use flm_common::{Shape, TokenId};
use flm_ops::{
    kernels::{
        conv::{
            SHORT_CONV_KERNEL_SIZE, SHORT_CONV_STATE_LEN, short_conv1d_decode_cpu,
            short_conv1d_decode_gpu, short_conv1d_prefill_cpu, short_conv1d_prefill_gpu,
        },
        mrope_positions::{MropeSegment, mrope_positions_flat_cpu, mrope_positions_gpu},
        rope::{
            MROPE_DEFAULT_SECTION, mrope_interleaved_cpu, mrope_interleaved_gpu, mrope_neox_cpu,
            mrope_neox_gpu, rope_interleaved_cpu, rope_interleaved_gpu, rope_neox_cpu,
            rope_neox_gpu,
        },
        sampling::{
            argmax_cpu, argmax_gpu, argmax_masked_cpu, repetition_penalty_cpu,
            repetition_penalty_gpu,
        },
    },
    tensor::GpuTensor,
};
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, TOL_ROPE_CPU_GPU_F32, rel_l2};

use super::{FastRng, setup_env, shape1};

#[test]
fn test_short_conv1d_decode_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let channels = 2048;
    let mut rng = FastRng::new(55555);

    let mut x = Vec::with_capacity(channels);
    let mut state = Vec::with_capacity(channels * SHORT_CONV_STATE_LEN);
    let mut weight = Vec::with_capacity(channels * SHORT_CONV_KERNEL_SIZE);

    for _ in 0..channels {
        x.push(rng.next_f32_range(-2.0, 2.0));
    }
    for _ in 0..channels * SHORT_CONV_STATE_LEN {
        state.push(rng.next_f32_range(-1.0, 1.0));
    }
    for _ in 0..channels * SHORT_CONV_KERNEL_SIZE {
        weight.push(rng.next_f32_range(-0.5, 0.5));
    }

    let mut cpu_state = state.clone();
    let mut cpu_out = vec![0.0f32; channels];
    short_conv1d_decode_cpu(&x, &weight, &mut cpu_state, &mut cpu_out);

    let x_gpu = GpuTensor::from_f32(ctx.clone(), shape1(channels), &x).unwrap();
    let w_gpu = GpuTensor::from_f32(
        ctx.clone(),
        shape1(channels * SHORT_CONV_KERNEL_SIZE),
        &weight,
    )
    .unwrap();
    let s_gpu =
        GpuTensor::from_f32(ctx.clone(), shape1(channels * SHORT_CONV_STATE_LEN), &state).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(channels)).unwrap();

    short_conv1d_decode_gpu(&reg.short_conv1d_decode, &x_gpu, &w_gpu, &s_gpu, &out_gpu).unwrap();

    let gpu_out_res = out_gpu.read_f32().unwrap();
    let gpu_state_res = s_gpu.read_f32().unwrap();

    let diff_out = rel_l2(&gpu_out_res, &cpu_out);
    assert!(
        diff_out < TOL_CPU_GPU_F32,
        "Conv out rel_l2 {diff_out} >= {TOL_CPU_GPU_F32}"
    );

    let diff_state = rel_l2(&gpu_state_res, &cpu_state);
    assert!(
        diff_state < TOL_CPU_GPU_F32,
        "Conv state rel_l2 {diff_state} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_sampling_argmax_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let size = 1024;
    let mut rng = FastRng::new(654_321);

    let mut logits = Vec::with_capacity(size);
    for _ in 0..size {
        logits.push(rng.next_f32_range(-10.0, 10.0));
    }
    logits[427] = 99.5;

    let cpu_best = argmax_cpu(&logits).expect("valid logits");
    assert_eq!(cpu_best, TokenId::new(427));

    let l_gpu = GpuTensor::from_f32(ctx.clone(), shape1(size), &logits).unwrap();
    let out_idx_gpu = GpuTensor::alloc_u32(ctx, shape1(1)).unwrap();

    argmax_gpu(&reg.argmax, &l_gpu, &out_idx_gpu, None).unwrap();
    let gpu_best = out_idx_gpu.read_tokens().unwrap()[0];
    assert_eq!(gpu_best, cpu_best);
}

#[test]
fn test_sampling_argmax_masked_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let size = 1024;
    let mut rng = FastRng::new(999_888);

    let mut logits = Vec::with_capacity(size);
    for _ in 0..size {
        logits.push(rng.next_f32_range(-10.0, 10.0));
    }
    let forbidden_peak = 427usize;
    let allowed_peak = 128usize;
    logits[forbidden_peak] = 99.5;
    logits[allowed_peak] = 75.0;

    let num_words = size.div_ceil(32);
    let mut mask_words = vec![u32::MAX; num_words];
    mask_words[forbidden_peak >> 5] &= !(1u32 << (forbidden_peak & 31));

    let cpu_best = argmax_masked_cpu(&logits, &mask_words).expect("valid masked logits");
    assert_eq!(cpu_best, TokenId::new(128));

    let l_gpu = GpuTensor::from_f32(ctx.clone(), shape1(size), &logits).unwrap();
    let mask_gpu = GpuTensor::from_u32(ctx.clone(), shape1(num_words), &mask_words).unwrap();
    let out_idx_gpu = GpuTensor::alloc_u32(ctx, shape1(1)).unwrap();

    argmax_gpu(&reg.argmax_masked, &l_gpu, &out_idx_gpu, Some(&mask_gpu)).unwrap();
    let gpu_best = out_idx_gpu.read_tokens().unwrap()[0];
    assert_eq!(gpu_best, cpu_best);
}

#[test]
fn test_sampling_argmax_all_negative_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let size = 1024;
    let mut rng = FastRng::new(112_233);

    // All logits are near -infinity (< -1e30)
    let mut logits = Vec::with_capacity(size);
    for _ in 0..size {
        logits.push(rng.next_f32_range(-1e35, -1e32));
    }
    let target_idx = 512usize;
    logits[target_idx] = -1e31;

    let cpu_best = argmax_cpu(&logits).expect("valid logits");
    assert_eq!(cpu_best, TokenId::new(512));

    let l_gpu = GpuTensor::from_f32(ctx.clone(), shape1(size), &logits).unwrap();
    let out_idx_gpu = GpuTensor::alloc_u32(ctx, shape1(1)).unwrap();

    argmax_gpu(&reg.argmax, &l_gpu, &out_idx_gpu, None).unwrap();
    let gpu_best = out_idx_gpu.read_tokens().unwrap()[0];
    assert_eq!(gpu_best, cpu_best);
}

#[test]
fn test_sampling_repetition_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let size = 1024;
    let mut rng = FastRng::new(654_321);

    let mut logits = Vec::with_capacity(size);
    for _ in 0..size {
        logits.push(rng.next_f32_range(-10.0, 10.0));
    }
    logits[427] = 99.5;

    // Test with duplicate context tokens
    let context_tokens = vec![
        TokenId::new(10),
        TokenId::new(427),
        TokenId::new(850),
        TokenId::new(427),
        TokenId::new(10),
        TokenId::new(427),
    ];
    let penalty = 1.25f32;

    let mut cpu_logits = logits.clone();
    repetition_penalty_cpu(&mut cpu_logits, &context_tokens, penalty);

    let l_gpu = GpuTensor::from_f32(ctx.clone(), shape1(size), &logits).unwrap();
    let tok_gpu =
        GpuTensor::from_tokens(ctx, shape1(context_tokens.len()), &context_tokens).unwrap();
    repetition_penalty_gpu(&reg.repetition_penalty, &l_gpu, &tok_gpu, penalty).unwrap();

    let gpu_logits_res = l_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_logits_res, &cpu_logits);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "Repetition penalty rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_rope_interleaved_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let total_tokens = 4;
    let num_heads = 16;
    let head_dim = 192;
    let pos_offset = 32;

    let total_elements = total_tokens * num_heads * head_dim;
    let mut rng = FastRng::new(30303);
    let mut data = Vec::with_capacity(total_elements);
    for _ in 0..total_elements {
        data.push(rng.next_f32_range(-3.0, 3.0));
    }

    let mut cpu_out = data.clone();
    rope_interleaved_cpu(&mut cpu_out, total_tokens, num_heads, head_dim, pos_offset);

    for t in 0..total_tokens {
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            assert_eq!(&cpu_out[base..base + 128], &data[base..base + 128]);
            assert_ne!(
                &cpu_out[base + 128..base + 192],
                &data[base + 128..base + 192]
            );
        }
    }

    let in_out_gpu = GpuTensor::from_f32(
        ctx,
        Shape::new(&[total_tokens, num_heads, head_dim]).unwrap(),
        &data,
    )
    .unwrap();

    rope_interleaved_gpu(
        &reg.rope_interleaved,
        &in_out_gpu,
        total_tokens,
        num_heads,
        head_dim,
        pos_offset,
    )
    .unwrap();

    let gpu_res = in_out_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_ROPE_CPU_GPU_F32,
        "rope_interleaved rel_l2 {diff} >= {TOL_ROPE_CPU_GPU_F32}"
    );
}

#[test]
fn test_rope_neox_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let total_tokens = 4;
    let num_heads = 16;
    let head_dim = 128;
    let pos_offset = 16;

    let total_elements = total_tokens * num_heads * head_dim;
    let mut rng = FastRng::new(40404);
    let mut data = Vec::with_capacity(total_elements);
    for _ in 0..total_elements {
        data.push(rng.next_f32_range(-3.0, 3.0));
    }

    let mut cpu_out = data.clone();
    rope_neox_cpu(&mut cpu_out, total_tokens, num_heads, head_dim, pos_offset);

    let in_out_gpu = GpuTensor::from_f32(
        ctx,
        Shape::new(&[total_tokens, num_heads, head_dim]).unwrap(),
        &data,
    )
    .unwrap();

    rope_neox_gpu(
        &reg.rope_neox,
        &in_out_gpu,
        total_tokens,
        num_heads,
        head_dim,
        pos_offset,
    )
    .unwrap();

    let gpu_res = in_out_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_ROPE_CPU_GPU_F32,
        "rope_neox rel_l2 {diff} >= {TOL_ROPE_CPU_GPU_F32}"
    );
}

#[test]
fn test_mrope_positions_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let grid_t = 2u32;
    let grid_h = 4u32;
    let grid_w = 4u32;
    let media_count = grid_t * grid_h * grid_w;
    let total_tokens = (1 + media_count + 1) as usize;

    let segments = vec![
        MropeSegment::text(0, 1, 0),
        MropeSegment::media(1, 1, grid_t, grid_h, grid_w),
        MropeSegment::text(1 + media_count, 1, 10),
    ];

    let mut cpu_out = vec![0u32; total_tokens * 3];
    mrope_positions_flat_cpu(&segments, total_tokens, &mut cpu_out).unwrap();

    let segments_u32: &[u32] = bytemuck::cast_slice(&segments);
    let seg_gpu =
        GpuTensor::from_u32(ctx.clone(), shape1(segments_u32.len()), segments_u32).unwrap();
    let out_gpu = GpuTensor::alloc_u32(ctx, Shape::new(&[total_tokens, 3]).unwrap()).unwrap();

    mrope_positions_gpu(
        &reg.mrope_positions,
        &seg_gpu,
        &out_gpu,
        total_tokens,
        segments.len(),
    )
    .unwrap();

    let gpu_res = out_gpu.read_u32().unwrap();
    assert_eq!(gpu_res, cpu_out, "mrope_positions GPU vs CPU mismatch");
}

#[test]
fn test_mrope_interleaved_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let total_tokens = 6;
    let num_heads = 16;
    let head_dim = 128;

    let total_elements = total_tokens * num_heads * head_dim;
    let mut rng = FastRng::new(50505);
    let mut data = Vec::with_capacity(total_elements);
    for _ in 0..total_elements {
        data.push(rng.next_f32_range(-3.0, 3.0));
    }

    let coords: Vec<[u32; 3]> = (0..total_tokens)
        .map(|i| {
            let p = match u32::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            [p, p + 1, p + 2]
        })
        .collect();

    let mut cpu_out = data.clone();
    mrope_interleaved_cpu(
        &mut cpu_out,
        total_tokens,
        num_heads,
        head_dim,
        &coords,
        MROPE_DEFAULT_SECTION,
    );

    let coords_flat: Vec<u32> = coords.iter().flat_map(|c| *c).collect();
    let pos_gpu = GpuTensor::from_u32(
        ctx.clone(),
        Shape::new(&[total_tokens, 3]).unwrap(),
        &coords_flat,
    )
    .unwrap();

    let in_out_gpu = GpuTensor::from_f32(
        ctx,
        Shape::new(&[total_tokens, num_heads, head_dim]).unwrap(),
        &data,
    )
    .unwrap();

    mrope_interleaved_gpu(
        &reg.mrope_interleaved,
        &in_out_gpu,
        &pos_gpu,
        total_tokens,
        num_heads,
        head_dim,
        MROPE_DEFAULT_SECTION,
    )
    .unwrap();

    let gpu_res = in_out_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_ROPE_CPU_GPU_F32,
        "mrope_interleaved rel_l2 {diff} >= {TOL_ROPE_CPU_GPU_F32}"
    );
}

#[test]
fn test_mrope_neox_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let total_tokens = 6;
    let num_heads = 16;
    let head_dim = 128;

    let total_elements = total_tokens * num_heads * head_dim;
    let mut rng = FastRng::new(60606);
    let mut data = Vec::with_capacity(total_elements);
    for _ in 0..total_elements {
        data.push(rng.next_f32_range(-3.0, 3.0));
    }

    let coords: Vec<[u32; 3]> = (0..total_tokens)
        .map(|i| {
            let p = match u32::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            [p, p + 2, p + 4]
        })
        .collect();

    let mut cpu_out = data.clone();
    mrope_neox_cpu(
        &mut cpu_out,
        total_tokens,
        num_heads,
        head_dim,
        &coords,
        MROPE_DEFAULT_SECTION,
    );

    let coords_flat: Vec<u32> = coords.iter().flat_map(|c| *c).collect();
    let pos_gpu = GpuTensor::from_u32(
        ctx.clone(),
        Shape::new(&[total_tokens, 3]).unwrap(),
        &coords_flat,
    )
    .unwrap();

    let in_out_gpu = GpuTensor::from_f32(
        ctx,
        Shape::new(&[total_tokens, num_heads, head_dim]).unwrap(),
        &data,
    )
    .unwrap();

    mrope_neox_gpu(
        &reg.mrope_neox,
        &in_out_gpu,
        &pos_gpu,
        total_tokens,
        num_heads,
        head_dim,
        MROPE_DEFAULT_SECTION,
    )
    .unwrap();

    let gpu_res = in_out_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_ROPE_CPU_GPU_F32,
        "mrope_neox rel_l2 {diff} >= {TOL_ROPE_CPU_GPU_F32}"
    );
}

struct ConvPrefillInputs {
    input_x: Vec<f32>,
    weights: Vec<f32>,
    init_state: Vec<f32>,
}

fn generate_conv_prefill_inputs(
    rng: &mut FastRng,
    seq_len: usize,
    channels: usize,
) -> ConvPrefillInputs {
    let mut input_x = Vec::with_capacity(seq_len * channels);
    for _ in 0..(seq_len * channels) {
        input_x.push(rng.next_f32_range(-2.0, 2.0));
    }
    let mut weights = Vec::with_capacity(channels * SHORT_CONV_KERNEL_SIZE);
    for _ in 0..(channels * SHORT_CONV_KERNEL_SIZE) {
        weights.push(rng.next_f32_range(-1.0, 1.0));
    }
    let mut init_state = Vec::with_capacity(channels * SHORT_CONV_STATE_LEN);
    for _ in 0..(channels * SHORT_CONV_STATE_LEN) {
        init_state.push(rng.next_f32_range(-1.0, 1.0));
    }
    ConvPrefillInputs {
        input_x,
        weights,
        init_state,
    }
}

#[test]
fn test_short_conv1d_prefill_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let channels = 2048;
    let seq_len = 5;
    let mut rng = FastRng::new(40404);
    let inputs = generate_conv_prefill_inputs(&mut rng, seq_len, channels);

    let mut cpu_out = vec![0.0f32; seq_len * channels];
    let mut cpu_state = inputs.init_state.clone();
    short_conv1d_prefill_cpu(
        &inputs.input_x,
        &inputs.weights,
        &mut cpu_state,
        seq_len,
        channels,
        &mut cpu_out,
    );

    let in_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[seq_len, channels]).unwrap(),
        &inputs.input_x,
    )
    .unwrap();
    let weight_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[channels, SHORT_CONV_KERNEL_SIZE]).unwrap(),
        &inputs.weights,
    )
    .unwrap();
    let state_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[channels, SHORT_CONV_STATE_LEN]).unwrap(),
        &inputs.init_state,
    )
    .unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, Shape::new(&[seq_len, channels]).unwrap()).unwrap();

    short_conv1d_prefill_gpu(
        &reg.short_conv1d_prefill,
        &in_gpu,
        &weight_gpu,
        &state_gpu,
        &out_gpu,
        seq_len,
        channels,
    )
    .unwrap();

    let diff_out = rel_l2(&out_gpu.read_f32().unwrap(), &cpu_out);
    assert!(diff_out < TOL_CPU_GPU_F32, "Conv out rel_l2 {diff_out}");
    let diff_state = rel_l2(&state_gpu.read_f32().unwrap(), &cpu_state);
    assert!(
        diff_state < TOL_CPU_GPU_F32,
        "Conv state rel_l2 {diff_state}"
    );
}
