/*! ---
name: image_patchify
description: "Fused image preprocessing: RGB8 read + resample (bicubic/bilinear) + normalize (mean/std) + patchify in merge-ordered layout [num_patches, C*T*P*P]."
types:
  - Scalar = enum(f32, f16)
params:
  - BICUBIC = bool
  - PATCH = u32
  - MERGE = u32
  - TEMPORAL = u32
  - WORKGROUP_SIZE = u32
test-matrix:
  - { Scalar: f32, BICUBIC: true, PATCH: 14, MERGE: 2, TEMPORAL: 1, WORKGROUP_SIZE: 256 }
  - { Scalar: f32, BICUBIC: false, PATCH: 14, MERGE: 2, TEMPORAL: 1, WORKGROUP_SIZE: 256 }
  - { Scalar: f32, BICUBIC: true, PATCH: 14, MERGE: 2, TEMPORAL: 2, WORKGROUP_SIZE: 256 }
  - { Scalar: f16, BICUBIC: false, PATCH: 14, MERGE: 2, TEMPORAL: 1, WORKGROUP_SIZE: 256 }
--- */

struct ImagePatchifyParams {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    rescale_factor: f32,
    mean_r: f32,
    mean_g: f32,
    mean_b: f32,
    std_r: f32,
    std_g: f32,
    std_b: f32,
    temporal_idx: u32,
    group_idx: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

var<push_constant> params: ImagePatchifyParams;

@group(0) @binding(0) var<storage, read> in_rgb8: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_patches: array<Scalar>;

fn get_rgb_channel(sx: u32, sy: u32, c: u32) -> f32 {
    let byte_idx = (sy * params.src_w + sx) * 3u + c;
    let word_idx = byte_idx / 4u;
    let shift = (byte_idx % 4u) * 8u;
    let byte_val = (in_rgb8[word_idx] >> shift) & 0xFFu;
    return f32(byte_val);
}

//!if BICUBIC
fn keys_bicubic(t: f32) -> f32 {
    let at = abs(t);
    if (at < 1.0) {
        return (1.5 * at - 2.5) * at * at + 1.0;
    } else if (at < 2.0) {
        return ((-0.5 * at + 2.5) * at - 4.0) * at + 2.0;
    }
    return 0.0;
}
//!endif

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn image_patchify_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let total_pixels = params.dst_w * params.dst_h;
    let pixel_idx = gid.x;
    if (pixel_idx >= total_pixels) {
        return;
    }

    let dst_x = pixel_idx % params.dst_w;
    let dst_y = pixel_idx / params.dst_w;

    var acc_r: f32 = 0.0;
    var acc_g: f32 = 0.0;
    var acc_b: f32 = 0.0;

//!if BICUBIC
    let scale_x = f32(params.dst_w) / f32(params.src_w);
    let filter_scale_x = max(1.0, 1.0 / scale_x);
    let radius_x = 2.0 * filter_scale_x;
    let center_x = (f32(dst_x) + 0.5) / scale_x - 0.5;

    let sx_min = u32(max(0.0, floor(center_x - radius_x) + 1.0));
    let sx_max = u32(min(f32(params.src_w - 1u), ceil(center_x + radius_x) - 1.0));

    let scale_y = f32(params.dst_h) / f32(params.src_h);
    let filter_scale_y = max(1.0, 1.0 / scale_y);
    let radius_y = 2.0 * filter_scale_y;
    let center_y = (f32(dst_y) + 0.5) / scale_y - 0.5;

    let sy_min = u32(max(0.0, floor(center_y - radius_y) + 1.0));
    let sy_max = u32(min(f32(params.src_h - 1u), ceil(center_y + radius_y) - 1.0));

    var sum_wx: f32 = 0.0;
    for (var sx = sx_min; sx <= sx_max; sx = sx + 1u) {
        sum_wx = sum_wx + keys_bicubic((f32(sx) - center_x) / filter_scale_x);
    }
    let inv_wx = select(1.0 / sum_wx, 1.0, sum_wx == 0.0);

    var sum_wy: f32 = 0.0;
    for (var sy = sy_min; sy <= sy_max; sy = sy + 1u) {
        sum_wy = sum_wy + keys_bicubic((f32(sy) - center_y) / filter_scale_y);
    }
    let inv_wy = select(1.0 / sum_wy, 1.0, sum_wy == 0.0);

    for (var sy = sy_min; sy <= sy_max; sy = sy + 1u) {
        let wy = keys_bicubic((f32(sy) - center_y) / filter_scale_y) * inv_wy;
        for (var sx = sx_min; sx <= sx_max; sx = sx + 1u) {
            let wx = keys_bicubic((f32(sx) - center_x) / filter_scale_x) * inv_wx;
            let w = wx * wy;

            let r = get_rgb_channel(sx, sy, 0u);
            let g = get_rgb_channel(sx, sy, 1u);
            let b = get_rgb_channel(sx, sy, 2u);

            acc_r = acc_r + w * r;
            acc_g = acc_g + w * g;
            acc_b = acc_b + w * b;
        }
    }
//!else
    let center_x = (f32(dst_x) * f32(params.src_w) + 0.5 * f32(params.src_w)) / f32(params.dst_w) - 0.5;
    let center_y = (f32(dst_y) * f32(params.src_h) + 0.5 * f32(params.src_h)) / f32(params.dst_h) - 0.5;

    let clamped_x = clamp(center_x, 0.0, f32(params.src_w - 1u));
    let x0 = u32(floor(clamped_x));
    let x1 = min(params.src_w - 1u, x0 + 1u);
    let fx = clamp(clamped_x - f32(x0), 0.0, 1.0);

    let clamped_y = clamp(center_y, 0.0, f32(params.src_h - 1u));
    let y0 = u32(floor(clamped_y));
    let y1 = min(params.src_h - 1u, y0 + 1u);
    let fy = clamp(clamped_y - f32(y0), 0.0, 1.0);

    let r00 = get_rgb_channel(x0, y0, 0u);
    let r10 = get_rgb_channel(x1, y0, 0u);
    let r01 = get_rgb_channel(x0, y1, 0u);
    let r11 = get_rgb_channel(x1, y1, 0u);
    let r_top = r00 + fx * (r10 - r00);
    let r_bot = r01 + fx * (r11 - r01);
    acc_r = r_top + fy * (r_bot - r_top);

    let g00 = get_rgb_channel(x0, y0, 1u);
    let g10 = get_rgb_channel(x1, y0, 1u);
    let g01 = get_rgb_channel(x0, y1, 1u);
    let g11 = get_rgb_channel(x1, y1, 1u);
    let g_top = g00 + fx * (g10 - g00);
    let g_bot = g01 + fx * (g11 - g01);
    acc_g = g_top + fy * (g_bot - g_top);

    let b00 = get_rgb_channel(x0, y0, 2u);
    let b10 = get_rgb_channel(x1, y0, 2u);
    let b01 = get_rgb_channel(x0, y1, 2u);
    let b11 = get_rgb_channel(x1, y1, 2u);
    let b_top = b00 + fx * (b10 - b00);
    let b_bot = b01 + fx * (b11 - b01);
    acc_b = b_top + fy * (b_bot - b_top);
//!endif

    let norm_r = (acc_r * params.rescale_factor - params.mean_r) / params.std_r;
    let norm_g = (acc_g * params.rescale_factor - params.mean_g) / params.std_g;
    let norm_b = (acc_b * params.rescale_factor - params.mean_b) / params.std_b;

    let p = PATCH;
    let m = MERGE;

    let py = dst_y / p;
    let px = dst_x / p;
    let in_py = dst_y % p;
    let in_px = dst_x % p;

    let grid_w = params.dst_w / p;
    let merged_w = grid_w / m;

    let m_row = py / m;
    let m_col = px / m;
    let in_m_row = py % m;
    let in_m_col = px % m;

    let spatial_patch_row = (m_row * merged_w + m_col) * (m * m) + (in_m_row * m + in_m_col);
    let num_spatial_patches = (params.dst_h / p) * (params.dst_w / p);
    let patch_row = params.group_idx * num_spatial_patches + spatial_patch_row;
    let p_area = p * p;
    let patch_stride = 3u * TEMPORAL * p_area;

    let base_col = in_py * p + in_px;
    let row_offset = patch_row * patch_stride;
    let temporal_channel_offset = params.temporal_idx * 3u * p_area;

    out_patches[row_offset + temporal_channel_offset + 0u * p_area + base_col] = Scalar(norm_r);
    out_patches[row_offset + temporal_channel_offset + 1u * p_area + base_col] = Scalar(norm_g);
    out_patches[row_offset + temporal_channel_offset + 2u * p_area + base_col] = Scalar(norm_b);
}
