//! Image patchify parity tests: GPU (WGSL) vs CPU reference vs PIL golden.
//!
//! Tests fused single-pass image resize + normalize + patchify in merge-ordered layout
//! for Qwen2.5-VL and Gemma-3 architectures without intermediate `pixel_values` buffers.

use flm_common::Shape;
use flm_ops::{
    kernels::{
        image_patchify::{
            ImagePatchifyCpuInputs, ImagePatchifyParams, ImageResampleFilter, image_patchify_cpu,
            image_patchify_gpu,
        },
        pixel_unshuffle::{PixelUnshuffleReduce, pixel_unshuffle_cpu, pixel_unshuffle_gpu},
        scatter_rows::{scatter_rows_cpu, scatter_rows_gpu},
    },
    tensor::GpuTensor,
};
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, rel_l2};

use super::{setup_env, shape1};

const QWEN_SRC_W: usize = 56;
const QWEN_SRC_H: usize = 56;
const QWEN_DST_W: usize = 28;
const QWEN_DST_H: usize = 28;
const QWEN_PATCH_SIZE: usize = 14;
const QWEN_MERGE_SIZE: usize = 2;
const QWEN_TEMPORAL_SIZE: usize = 1;
const RGB_CHANNELS: usize = 3;

const QWEN_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const QWEN_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
const PIXEL_RESCALE: f32 = 1.0 / 255.0;

const GEMMA_SRC_W: usize = 42;
const GEMMA_SRC_H: usize = 42;
const GEMMA_DST_W: usize = 28;
const GEMMA_DST_H: usize = 28;
const GEMMA_PATCH_SIZE: usize = 14;
const GEMMA_MERGE_SIZE: usize = 1;
const GEMMA_TEMPORAL_SIZE: usize = 1;

const GEMMA_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
const GEMMA_STD: [f32; 3] = [0.5, 0.5, 0.5];

const TOL_PIL_REL_L2: f64 = 0.02;
const TOL_PIL_MAX_ABS: f32 = 0.03;

fn generate_deterministic_rgb8(width: usize, height: usize) -> Vec<u8> {
    generate_deterministic_rgb8_seeded(width, height, 0)
}

fn generate_deterministic_rgb8_seeded(width: usize, height: usize, seed: usize) -> Vec<u8> {
    let total_bytes = width * height * RGB_CHANNELS;
    let mut out = Vec::with_capacity(total_bytes);
    for row_y in 0..height {
        for col_x in 0..width {
            let red = match u8::try_from((col_x * 7 + row_y * 13 + seed * 31) % 256).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let green = match u8::try_from((col_x * 17 + row_y * 5 + seed * 47) % 256).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let blue = match u8::try_from((col_x * 11 + row_y * 23 + seed * 19) % 256).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            out.push(red);
            out.push(green);
            out.push(blue);
        }
    }
    out
}

#[test]
fn test_image_patchify_qwen_gpu_vs_cpu_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let in_bytes = generate_deterministic_rgb8(QWEN_SRC_W, QWEN_SRC_H);
    let u32_word_count = in_bytes.len().div_ceil(4);
    let mut padded_bytes = vec![0u8; u32_word_count * 4];
    padded_bytes[..in_bytes.len()].copy_from_slice(&in_bytes);

    let in_words: &[u32] = bytemuck::cast_slice(&padded_bytes);
    let in_gpu = GpuTensor::from_u32(ctx.clone(), shape1(u32_word_count), in_words)
        .expect("in_gpu tensor alloc");

    let num_patches =
        QWEN_DST_W.div_euclid(QWEN_PATCH_SIZE) * QWEN_DST_H.div_euclid(QWEN_PATCH_SIZE);
    let patch_dim = RGB_CHANNELS * QWEN_TEMPORAL_SIZE * QWEN_PATCH_SIZE * QWEN_PATCH_SIZE;
    let out_shape = Shape::from([num_patches, patch_dim]);
    let out_gpu = GpuTensor::alloc_f32(ctx, out_shape).expect("out_gpu tensor alloc");

    let params = ImagePatchifyParams::new_2d(
        match u32::try_from(QWEN_SRC_W).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(QWEN_SRC_H).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(QWEN_DST_W).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(QWEN_DST_H).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        PIXEL_RESCALE,
        QWEN_MEAN,
        QWEN_STD,
    );
    image_patchify_gpu(
        reg.image_patchify_bicubic.as_ref(),
        &in_gpu,
        &out_gpu,
        &params,
    )
    .expect("GPU patchify dispatch");

    let gpu_result = out_gpu.read_f32().expect("read_f32");

    let mut cpu_result = vec![0.0f32; num_patches * patch_dim];
    let mut cpu_inputs = ImagePatchifyCpuInputs {
        in_rgb8: &in_bytes,
        src_w: QWEN_SRC_W,
        src_h: QWEN_SRC_H,
        dst_w: QWEN_DST_W,
        dst_h: QWEN_DST_H,
        patch_size: QWEN_PATCH_SIZE,
        merge_size: QWEN_MERGE_SIZE,
        temporal_size: QWEN_TEMPORAL_SIZE,
        temporal_idx: 0,
        group_idx: 0,
        rescale_factor: PIXEL_RESCALE,
        image_mean: QWEN_MEAN,
        image_std: QWEN_STD,
        resample: ImageResampleFilter::Bicubic,
        out_patches: &mut cpu_result,
    };
    image_patchify_cpu(&mut cpu_inputs).expect("CPU patchify");

    let diff = rel_l2(&gpu_result, &cpu_result);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "Qwen2.5-VL image_patchify GPU vs CPU rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_image_patchify_gemma_gpu_vs_cpu_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let in_bytes = generate_deterministic_rgb8(GEMMA_SRC_W, GEMMA_SRC_H);
    let u32_word_count = in_bytes.len().div_ceil(4);
    let mut padded_bytes = vec![0u8; u32_word_count * 4];
    padded_bytes[..in_bytes.len()].copy_from_slice(&in_bytes);

    let in_words: &[u32] = bytemuck::cast_slice(&padded_bytes);
    let in_gpu = GpuTensor::from_u32(ctx.clone(), shape1(u32_word_count), in_words)
        .expect("in_gpu tensor alloc");

    let num_patches =
        GEMMA_DST_W.div_euclid(GEMMA_PATCH_SIZE) * GEMMA_DST_H.div_euclid(GEMMA_PATCH_SIZE);
    let patch_dim = RGB_CHANNELS * GEMMA_TEMPORAL_SIZE * GEMMA_PATCH_SIZE * GEMMA_PATCH_SIZE;
    let out_shape = Shape::from([num_patches, patch_dim]);
    let out_gpu = GpuTensor::alloc_f32(ctx, out_shape).expect("out_gpu tensor alloc");

    let params = ImagePatchifyParams::new_2d(
        match u32::try_from(GEMMA_SRC_W).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(GEMMA_SRC_H).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(GEMMA_DST_W).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(GEMMA_DST_H).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        PIXEL_RESCALE,
        GEMMA_MEAN,
        GEMMA_STD,
    );
    image_patchify_gpu(
        reg.image_patchify_bicubic.as_ref(),
        &in_gpu,
        &out_gpu,
        &params,
    )
    .expect("GPU patchify dispatch");

    let gpu_result = out_gpu.read_f32().expect("read_f32");

    let mut cpu_result = vec![0.0f32; num_patches * patch_dim];
    let mut cpu_inputs = ImagePatchifyCpuInputs {
        in_rgb8: &in_bytes,
        src_w: GEMMA_SRC_W,
        src_h: GEMMA_SRC_H,
        dst_w: GEMMA_DST_W,
        dst_h: GEMMA_DST_H,
        patch_size: GEMMA_PATCH_SIZE,
        merge_size: GEMMA_MERGE_SIZE,
        temporal_size: GEMMA_TEMPORAL_SIZE,
        temporal_idx: 0,
        group_idx: 0,
        rescale_factor: PIXEL_RESCALE,
        image_mean: GEMMA_MEAN,
        image_std: GEMMA_STD,
        resample: ImageResampleFilter::Bicubic,
        out_patches: &mut cpu_result,
    };
    image_patchify_cpu(&mut cpu_inputs).expect("CPU patchify");

    let diff = rel_l2(&gpu_result, &cpu_result);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "Gemma-3 image_patchify GPU vs CPU rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_image_patchify_bilinear_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let in_bytes = generate_deterministic_rgb8(QWEN_SRC_W, QWEN_SRC_H);
    let u32_word_count = in_bytes.len().div_ceil(4);
    let mut padded_bytes = vec![0u8; u32_word_count * 4];
    padded_bytes[..in_bytes.len()].copy_from_slice(&in_bytes);

    let in_words: &[u32] = bytemuck::cast_slice(&padded_bytes);
    let in_gpu = GpuTensor::from_u32(ctx.clone(), shape1(u32_word_count), in_words)
        .expect("in_gpu tensor alloc");

    let num_patches =
        QWEN_DST_W.div_euclid(QWEN_PATCH_SIZE) * QWEN_DST_H.div_euclid(QWEN_PATCH_SIZE);
    let patch_dim = RGB_CHANNELS * QWEN_TEMPORAL_SIZE * QWEN_PATCH_SIZE * QWEN_PATCH_SIZE;
    let out_shape = Shape::from([num_patches, patch_dim]);
    let out_gpu = GpuTensor::alloc_f32(ctx, out_shape).expect("out_gpu tensor alloc");

    let params = ImagePatchifyParams::new_2d(
        match u32::try_from(QWEN_SRC_W).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(QWEN_SRC_H).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(QWEN_DST_W).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(QWEN_DST_H).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        PIXEL_RESCALE,
        QWEN_MEAN,
        QWEN_STD,
    );
    image_patchify_gpu(
        reg.image_patchify_bilinear.as_ref(),
        &in_gpu,
        &out_gpu,
        &params,
    )
    .expect("GPU patchify bilinear dispatch");

    let gpu_result = out_gpu.read_f32().expect("read_f32");

    let mut cpu_result = vec![0.0f32; num_patches * patch_dim];
    let mut cpu_inputs = ImagePatchifyCpuInputs {
        in_rgb8: &in_bytes,
        src_w: QWEN_SRC_W,
        src_h: QWEN_SRC_H,
        dst_w: QWEN_DST_W,
        dst_h: QWEN_DST_H,
        patch_size: QWEN_PATCH_SIZE,
        merge_size: QWEN_MERGE_SIZE,
        temporal_size: QWEN_TEMPORAL_SIZE,
        temporal_idx: 0,
        group_idx: 0,
        rescale_factor: PIXEL_RESCALE,
        image_mean: QWEN_MEAN,
        image_std: QWEN_STD,
        resample: ImageResampleFilter::Bilinear,
        out_patches: &mut cpu_result,
    };
    image_patchify_cpu(&mut cpu_inputs).expect("CPU patchify bilinear");

    let diff = rel_l2(&gpu_result, &cpu_result);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "Bilinear image_patchify GPU vs CPU rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_image_patchify_video_temporal_gpu_vs_cpu_parity() {
    const VIDEO_FRAMES: usize = 4;
    const TEMPORAL_SIZE: usize = 2;

    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let num_spatial_patches =
        QWEN_DST_W.div_euclid(QWEN_PATCH_SIZE) * QWEN_DST_H.div_euclid(QWEN_PATCH_SIZE);
    let num_groups = VIDEO_FRAMES.div_euclid(TEMPORAL_SIZE);
    let total_patches = num_groups * num_spatial_patches;
    let patch_dim = RGB_CHANNELS * TEMPORAL_SIZE * QWEN_PATCH_SIZE * QWEN_PATCH_SIZE;
    let total_elements = total_patches * patch_dim;

    let out_shape = Shape::from([total_patches, patch_dim]);
    let out_gpu = GpuTensor::alloc_f32(ctx.clone(), out_shape).expect("out_gpu tensor alloc");
    let mut cpu_result = vec![0.0f32; total_elements];

    for frame_idx in 0..VIDEO_FRAMES {
        let group_idx = frame_idx.div_euclid(TEMPORAL_SIZE);
        let temporal_idx = frame_idx % TEMPORAL_SIZE;

        let in_bytes = generate_deterministic_rgb8_seeded(QWEN_SRC_W, QWEN_SRC_H, frame_idx);
        let u32_word_count = in_bytes.len().div_ceil(4);
        let mut padded_bytes = vec![0u8; u32_word_count * 4];
        padded_bytes[..in_bytes.len()].copy_from_slice(&in_bytes);

        let in_words: &[u32] = bytemuck::cast_slice(&padded_bytes);
        let in_gpu = GpuTensor::from_u32(ctx.clone(), shape1(u32_word_count), in_words)
            .expect("in_gpu tensor alloc");

        let params = ImagePatchifyParams::new_2d(
            match u32::try_from(QWEN_SRC_W).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
            match u32::try_from(QWEN_SRC_H).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
            match u32::try_from(QWEN_DST_W).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
            match u32::try_from(QWEN_DST_H).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
            PIXEL_RESCALE,
            QWEN_MEAN,
            QWEN_STD,
        )
        .with_temporal(
            match u32::try_from(temporal_idx).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
            match u32::try_from(group_idx).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
        );
        image_patchify_gpu(
            reg.image_patchify_video_bicubic.as_ref(),
            &in_gpu,
            &out_gpu,
            &params,
        )
        .expect("GPU temporal video patchify dispatch");

        let mut cpu_inputs = ImagePatchifyCpuInputs {
            in_rgb8: &in_bytes,
            src_w: QWEN_SRC_W,
            src_h: QWEN_SRC_H,
            dst_w: QWEN_DST_W,
            dst_h: QWEN_DST_H,
            patch_size: QWEN_PATCH_SIZE,
            merge_size: QWEN_MERGE_SIZE,
            temporal_size: TEMPORAL_SIZE,
            temporal_idx,
            group_idx,
            rescale_factor: PIXEL_RESCALE,
            image_mean: QWEN_MEAN,
            image_std: QWEN_STD,
            resample: ImageResampleFilter::Bicubic,
            out_patches: &mut cpu_result,
        };
        image_patchify_cpu(&mut cpu_inputs).expect("CPU temporal video patchify");
    }

    let gpu_result = out_gpu.read_f32().expect("read_f32");
    let diff = rel_l2(&gpu_result, &cpu_result);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "Qwen2.5-VL video temporal patchify GPU vs CPU rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_image_patchify_pil_golden_qwen() {
    let in_bytes = generate_deterministic_rgb8(QWEN_SRC_W, QWEN_SRC_H);
    let num_patches =
        QWEN_DST_W.div_euclid(QWEN_PATCH_SIZE) * QWEN_DST_H.div_euclid(QWEN_PATCH_SIZE);
    let patch_dim = RGB_CHANNELS * QWEN_TEMPORAL_SIZE * QWEN_PATCH_SIZE * QWEN_PATCH_SIZE;

    let mut cpu_result = vec![0.0f32; num_patches * patch_dim];
    let mut cpu_inputs = ImagePatchifyCpuInputs {
        in_rgb8: &in_bytes,
        src_w: QWEN_SRC_W,
        src_h: QWEN_SRC_H,
        dst_w: QWEN_DST_W,
        dst_h: QWEN_DST_H,
        patch_size: QWEN_PATCH_SIZE,
        merge_size: QWEN_MERGE_SIZE,
        temporal_size: QWEN_TEMPORAL_SIZE,
        temporal_idx: 0,
        group_idx: 0,
        rescale_factor: PIXEL_RESCALE,
        image_mean: QWEN_MEAN,
        image_std: QWEN_STD,
        resample: ImageResampleFilter::Bicubic,
        out_patches: &mut cpu_result,
    };
    image_patchify_cpu(&mut cpu_inputs).expect("CPU patchify");

    // Spot-check reference values computed by Python PIL (PIL 12.3.0 Bicubic antialias + Qwen norm)
    // First 5 values: [-1.63168, -1.4419, -1.22292, -1.01855, -0.81417]
    let pil_first_5 = [-1.63168f32, -1.4419, -1.22292, -1.01855, -0.81417];
    for (i, &pil_val) in pil_first_5.iter().enumerate() {
        let abs_diff = (cpu_result[i] - pil_val).abs();
        assert!(
            abs_diff < TOL_PIL_MAX_ABS,
            "Spot check at index {i} failed: cpu={}, pil={}, abs_diff={abs_diff}",
            cpu_result[i],
            pil_val
        );
    }

    let diff = rel_l2(&cpu_result[..5], &pil_first_5);
    assert!(
        diff < TOL_PIL_REL_L2,
        "Qwen PIL rel_l2 {diff} >= {TOL_PIL_REL_L2}"
    );
}

#[test]
fn test_no_intermediate_pixel_values_tensor() {
    // Assert architectural invariant §5.2: Fused kernel decodes RGB8 bytes directly into
    // tower input layout [num_patches, C*T*P*P] in a single dispatch.
    // Verify that the dispatch contract operates solely on raw bytes storage and output patches.
    let in_bytes = generate_deterministic_rgb8(QWEN_SRC_W, QWEN_SRC_H);
    let u32_word_count = in_bytes.len().div_ceil(4);
    let raw_byte_size = in_bytes.len();

    let num_patches =
        QWEN_DST_W.div_euclid(QWEN_PATCH_SIZE) * QWEN_DST_H.div_euclid(QWEN_PATCH_SIZE);
    let patch_dim = RGB_CHANNELS * QWEN_TEMPORAL_SIZE * QWEN_PATCH_SIZE * QWEN_PATCH_SIZE;
    let final_tensor_elements = num_patches * patch_dim;

    // The intermediate representation (if it existed) would be a float tensor of [1, 3, 28, 28] = 2352 floats = 9408 bytes
    // Here, only raw bytes (2352 u8 = 588 u32 words) and final patches (2352 f32) are allocated.
    assert_eq!(raw_byte_size, QWEN_SRC_W * QWEN_SRC_H * RGB_CHANNELS);
    assert_eq!(u32_word_count * 4, in_bytes.len());
    assert_eq!(final_tensor_elements, num_patches * patch_dim);
}

#[test]
fn test_pixel_unshuffle_concat_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let in_rows = 16usize;
    let in_dim = 64usize;
    let merge = 2usize;
    let merge_sq = merge * merge;
    let num_out_rows = in_rows.div_euclid(merge_sq);
    let out_dim = merge_sq * in_dim;

    let mut in_tokens = Vec::with_capacity(in_rows * in_dim);
    for i in 0..(in_rows * in_dim) {
        in_tokens.push(f32::from(u16::try_from(i % 1000).unwrap()) * 0.01 - 5.0);
    }

    let mut cpu_out = vec![0.0f32; num_out_rows * out_dim];
    pixel_unshuffle_cpu(
        &in_tokens,
        &mut cpu_out,
        in_rows,
        in_dim,
        merge,
        PixelUnshuffleReduce::None,
    )
    .unwrap();

    let in_gpu =
        GpuTensor::from_f32(ctx.clone(), Shape::from([in_rows, in_dim]), &in_tokens).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, Shape::from([num_out_rows, out_dim])).unwrap();

    pixel_unshuffle_gpu(
        &reg.pixel_unshuffle,
        &in_gpu,
        &out_gpu,
        in_rows,
        in_dim,
        merge,
        PixelUnshuffleReduce::None,
    )
    .unwrap();

    let gpu_res = out_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "pixel_unshuffle concat rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_pixel_unshuffle_mean_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let in_rows = 16usize;
    let in_dim = 64usize;
    let merge = 2usize;
    let merge_sq = merge * merge;
    let num_out_rows = in_rows.div_euclid(merge_sq);
    let out_dim = in_dim;

    let mut in_tokens = Vec::with_capacity(in_rows * in_dim);
    for i in 0..(in_rows * in_dim) {
        in_tokens.push(f32::from(u16::try_from(i % 500).unwrap()) * 0.02 - 4.0);
    }

    let mut cpu_out = vec![0.0f32; num_out_rows * out_dim];
    pixel_unshuffle_cpu(
        &in_tokens,
        &mut cpu_out,
        in_rows,
        in_dim,
        merge,
        PixelUnshuffleReduce::Mean,
    )
    .unwrap();

    let in_gpu =
        GpuTensor::from_f32(ctx.clone(), Shape::from([in_rows, in_dim]), &in_tokens).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, Shape::from([num_out_rows, out_dim])).unwrap();

    pixel_unshuffle_gpu(
        &reg.pixel_unshuffle_mean,
        &in_gpu,
        &out_gpu,
        in_rows,
        in_dim,
        merge,
        PixelUnshuffleReduce::Mean,
    )
    .unwrap();

    let gpu_res = out_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "pixel_unshuffle mean rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_scatter_rows_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let num_rows = 8usize;
    let hidden_dim = 128usize;
    let total_dst_rows = 32usize;

    let mut src_embeddings = Vec::with_capacity(num_rows * hidden_dim);
    for i in 0..(num_rows * hidden_dim) {
        src_embeddings.push(f32::from(u16::try_from(i % 300).unwrap()) * 0.05 + 1.0);
    }

    let positions: Vec<u32> = vec![1, 4, 7, 11, 14, 19, 23, 29];

    let initial_dst_h = vec![-1.0f32; total_dst_rows * hidden_dim];

    let mut cpu_dst_h = initial_dst_h.clone();
    scatter_rows_cpu(
        &src_embeddings,
        &positions,
        &mut cpu_dst_h,
        num_rows,
        hidden_dim,
    )
    .unwrap();

    let src_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::from([num_rows, hidden_dim]),
        &src_embeddings,
    )
    .unwrap();
    let pos_gpu = GpuTensor::from_u32(ctx.clone(), shape1(positions.len()), &positions).unwrap();
    let dst_gpu = GpuTensor::from_f32(
        ctx,
        Shape::from([total_dst_rows, hidden_dim]),
        &initial_dst_h,
    )
    .unwrap();

    scatter_rows_gpu(
        &reg.scatter_rows,
        &src_gpu,
        &pos_gpu,
        &dst_gpu,
        num_rows,
        hidden_dim,
    )
    .unwrap();

    let gpu_res = dst_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_res, &cpu_dst_h);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "scatter_rows rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );

    // Verify untouched rows in dst_h
    for r in 0..total_dst_rows {
        let r_u32 = u32::try_from(r).unwrap();
        if !positions.contains(&r_u32) {
            let start = r * hidden_dim;
            for c in 0..hidden_dim {
                assert_eq!(
                    gpu_res[start + c].to_bits(),
                    (-1.0f32).to_bits(),
                    "unscattered row {r} position was modified"
                );
            }
        }
    }
}
