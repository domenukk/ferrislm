/*! ---
name: qmv_affine8
description: "8-bit affine quantization, dequantization, and matrix-vector multiplication (MLX affine format, 4 bytes per u32) for ferrisLM"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - BYTES_PER_WORD = u32
  - QUANT_GROUP_SIZE = u32
  - WORDS_PER_GROUP = u32
  - SUBGROUP = bool
  - WITH_BIAS = bool
  - QUANTIZE = bool
  - DEQUANT = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, BYTES_PER_WORD: 4, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, SUBGROUP: false, WITH_BIAS: false, QUANTIZE: false, DEQUANT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, BYTES_PER_WORD: 4, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, SUBGROUP: false, WITH_BIAS: true, QUANTIZE: false, DEQUANT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 32, BYTES_PER_WORD: 4, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, SUBGROUP: true, WITH_BIAS: false, QUANTIZE: false, DEQUANT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 32, BYTES_PER_WORD: 4, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, SUBGROUP: true, WITH_BIAS: true, QUANTIZE: false, DEQUANT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, BYTES_PER_WORD: 4, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, SUBGROUP: true, WITH_BIAS: false, QUANTIZE: false, DEQUANT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, BYTES_PER_WORD: 4, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, SUBGROUP: true, WITH_BIAS: true, QUANTIZE: false, DEQUANT: false }
  - { Scalar: f16, WORKGROUP_SIZE: 64, BYTES_PER_WORD: 4, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, SUBGROUP: true, WITH_BIAS: true, QUANTIZE: false, DEQUANT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, BYTES_PER_WORD: 4, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, SUBGROUP: true, WITH_BIAS: false, QUANTIZE: false, DEQUANT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, BYTES_PER_WORD: 4, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, SUBGROUP: true, WITH_BIAS: true, QUANTIZE: false, DEQUANT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, BYTES_PER_WORD: 4, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, SUBGROUP: false, WITH_BIAS: false, QUANTIZE: true, DEQUANT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, BYTES_PER_WORD: 4, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, SUBGROUP: false, WITH_BIAS: false, QUANTIZE: false, DEQUANT: true }
--- */

//!if QUANTIZE

struct QuantizeAffine8Params {
    out_features: u32,
    in_features: u32,
    estimator: u32,
    total_groups: u32,
}

var<push_constant> params: QuantizeAffine8Params;

@group(0) @binding(0) var<storage, read> in_weights: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_w_q: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_scales: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> out_biases: array<Scalar>;

// The group search, MSE grid and byte packing are shared with the 4-bit path; only the
// per-element nearest-code search below is specific to 8-bit.
//!include "./include/quantize_core.tmpl.wgsl" with Scalar = Scalar, QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, WORDS_PER_GROUP = WORDS_PER_GROUP, CODES_PER_WORD = BYTES_PER_WORD, CODE_BITS = 8, MAX_CODE = 255

const MAX_BYTE_U32: u32 = 255u;

// Division-free and FMA-free 8-bit binary search matching `flm_quant::affine8::quantize_element_byte`.
fn quantize_element_code(x: f32, scale: f32, bias: f32) -> u32 {
    if (scale <= 0.0) {
        return 0u;
    }
    var lo: u32 = 0u;
    var hi: u32 = MAX_BYTE_U32;
    loop {
        if (lo + 1u >= hi) {
            break;
        }
        let mid: u32 = (lo + hi) >> 1u;
        let scaled: f32 = barrier_f32(scale * f32(mid));
        let recon: f32 = barrier_f32(scaled + bias);
        if (recon <= x) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let recon_lo: f32 = barrier_f32(barrier_f32(scale * f32(lo)) + bias);
    let recon_hi: f32 = barrier_f32(barrier_f32(scale * f32(hi)) + bias);
    let err_lo: f32 = abs(barrier_f32(x - recon_lo));
    let err_hi: f32 = abs(barrier_f32(x - recon_hi));
    return select(lo, hi, err_hi < err_lo);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn quantize_affine8_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    quantize_affine_group(gid.x);
}

//!elif DEQUANT

struct DequantAffine8Params {
    total_elements: u32,
    in_features: u32,
}

var<push_constant> params: DequantAffine8Params;

@group(0) @binding(0) var<storage, read> w_q: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<Scalar>;
@group(0) @binding(2) var<storage, read> biases: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> out_f32: array<Scalar>;

//!include "./include/dequant_core.tmpl.wgsl" with Scalar = Scalar, QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, CODES_PER_WORD = BYTES_PER_WORD, CODE_BITS = 8

@compute @workgroup_size(WORKGROUP_SIZE)
fn dequant_affine8_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    dequant_affine_element_2d(gid, num_wg, WORKGROUP_SIZE);
}

//!else


//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

struct QmvAffine8Params {
    out_features: u32,
    in_features: u32,
}

var<push_constant> params: QmvAffine8Params;

@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> w_q: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<Scalar>;
@group(0) @binding(3) var<storage, read> biases: array<Scalar>;
@group(0) @binding(4) var<storage, read_write> out_y: array<Scalar>;
//!if WITH_BIAS
@group(0) @binding(5) var<storage, read> proj_bias: array<Scalar>;
//!endif

//!include "./include/qgemv_row_prologue.tmpl.wgsl" with QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, CODES_PER_WORD = BYTES_PER_WORD

var<workgroup> wg_affine8_half_scratch: array<Scalar, WORKGROUP_SIZE>;

//!if SUBGROUP
/// One butterfly step of the 64-lane half-row sum: adds the partner value at lane `tid ^ offset`.
///
/// Partners inside the same subgroup (`offset < sg_size`) are exchanged with a shuffle; partners
/// in another subgroup go through workgroup memory. The shuffle MUST only be issued when
/// `offset < sg_size`: it used to run unconditionally (its result discarded by a `select` when
/// the partner lived in another subgroup), and on Apple GPUs via MoltenVK an XOR mask at or above
/// the SIMD width (32 with `WORKGROUP_SIZE = 128`) corrupted the reduction nondeterministically
/// (~60-90% of dispatches off by 1-10% rel-L2), whereas the shared-memory-only variant and this
/// guarded form are exact. `sg_size` is uniform, so every invocation takes the same branch and
/// the barriers stay in uniform control flow.
fn affine8_half_subgroup_step(val: Scalar, offset: u32, tid: u32, sg_size: u32) -> Scalar {
    if (offset < sg_size) {
        return val + subgroupShuffleXor(val, offset);
    }
    wg_affine8_half_scratch[tid] = val;
    workgroupBarrier();
    let cross = wg_affine8_half_scratch[tid ^ offset];
    workgroupBarrier();
    return val + cross;
}

fn affine8_reduce_half_row64(partial_in: Scalar, tid: u32, sg_size: u32) -> Scalar {
    var partial = partial_in;
    partial = affine8_half_subgroup_step(partial, 32u, tid, sg_size);
    partial = affine8_half_subgroup_step(partial, 16u, tid, sg_size);
    partial = affine8_half_subgroup_step(partial, 8u, tid, sg_size);
    partial = affine8_half_subgroup_step(partial, 4u, tid, sg_size);
    partial = affine8_half_subgroup_step(partial, 2u, tid, sg_size);
    partial = affine8_half_subgroup_step(partial, 1u, tid, sg_size);
    return partial;
}
//!else
fn affine8_reduce_half_row64(partial_in: Scalar, tid: u32) -> Scalar {
    var partial = partial_in;
    for (var offset = 32u; offset > 0u; offset >>= 1u) {
        wg_affine8_half_scratch[tid] = partial;
        workgroupBarrier();
        partial = partial + wg_affine8_half_scratch[tid ^ offset];
        workgroupBarrier();
    }
    return partial;
}
//!endif

fn load_x_masked(x_base: u32, col: u32, in_feat: u32) -> Scalar {
    if (col < in_feat) {
        return in_x[x_base + col];
    }
    return Scalar(0.0);
}

fn store_affine8_out(dst_idx: u32, val: Scalar, accumulate: bool) {
    if (accumulate) {
        out_y[dst_idx] = out_y[dst_idx] + val;
    } else {
        out_y[dst_idx] = val;
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn qmv_affine8_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32
//!endif
) {
    let raw_u32_per_row = (params.in_features + BYTES_PER_WORD - 1u) / BYTES_PER_WORD;
    let multi_row = (WORKGROUP_SIZE == 128u) && (raw_u32_per_row <= 64u);
    let out_feat = params.out_features & 0x7FFFFFFFu;
    let accumulate = (params.out_features & 0x80000000u) != 0u;
    let batch_row = wid.z;
    let x_base = batch_row * params.in_features;
    let y_base = batch_row * out_feat;

    if (multi_row) {
        let tid = lid.x;
        let row_sub_id = tid / 64u;
        let local_tid = tid & 63u;
        let wg_linear = wid.x + wid.y * 65535u;
        let out_row = wg_linear * 2u + row_sub_id;
        let valid_row = out_row < out_feat;
        let num_groups = select(0u, (params.in_features + QUANT_GROUP_SIZE - 1u) / QUANT_GROUP_SIZE, valid_row);
        let row_u32 = out_row * raw_u32_per_row;
        let row_sb = out_row * num_groups;

        var thread_acc = Scalar(0.0);
        let active_u32_per_row = select(0u, raw_u32_per_row, valid_row);
        var w_idx = local_tid;
        while (w_idx < active_u32_per_row) {
            let g = w_idx / WORDS_PER_GROUP;
            let packed = w_q[row_u32 + w_idx];
            let col0 = w_idx * BYTES_PER_WORD;
            let x0 = load_x_masked(x_base, col0 + 0u, params.in_features);
            let x1 = load_x_masked(x_base, col0 + 1u, params.in_features);
            let x2 = load_x_masked(x_base, col0 + 2u, params.in_features);
            let x3 = load_x_masked(x_base, col0 + 3u, params.in_features);
            let b0 = Scalar(packed & 0xFFu);
            let b1 = Scalar((packed >> 8u) & 0xFFu);
            let b2 = Scalar((packed >> 16u) & 0xFFu);
            let b3 = Scalar((packed >> 24u) & 0xFFu);
            let acc_d = b0 * x0 + b1 * x1 + b2 * x2 + b3 * x3;
            let acc_s = x0 + x1 + x2 + x3;
            thread_acc += scales[row_sb + g] * acc_d + biases[row_sb + g] * acc_s;
            w_idx += 64u;
        }
//!if SUBGROUP
        let total = affine8_reduce_half_row64(thread_acc, tid, sg_size);
//!else
        let total = affine8_reduce_half_row64(thread_acc, tid);
//!endif
        if (local_tid == 0u && valid_row) {
//!if WITH_BIAS
            store_affine8_out(y_base + out_row, total + proj_bias[out_row], accumulate);
//!else
            store_affine8_out(y_base + out_row, total, accumulate);
//!endif
        }
        return;
    }

    let row = evaluate_qgemv_row(wid, lid);

    let row_u32 = row.out_row * row.u32_per_row;
    let row_sb = row.out_row * row.num_groups;

    var thread_acc = Scalar(0.0);
    let active_u32_per_row = select(0u, row.u32_per_row, row.valid_row);
    var w_idx = row.tid;
    while (w_idx < active_u32_per_row) {
        let g = w_idx / WORDS_PER_GROUP;
        let packed = w_q[row_u32 + w_idx];
        let col0 = w_idx * BYTES_PER_WORD;
        let x0 = load_x_masked(x_base, col0 + 0u, row.in_feat);
        let x1 = load_x_masked(x_base, col0 + 1u, row.in_feat);
        let x2 = load_x_masked(x_base, col0 + 2u, row.in_feat);
        let x3 = load_x_masked(x_base, col0 + 3u, row.in_feat);
        let b0 = Scalar(packed & 0xFFu);
        let b1 = Scalar((packed >> 8u) & 0xFFu);
        let b2 = Scalar((packed >> 16u) & 0xFFu);
        let b3 = Scalar((packed >> 24u) & 0xFFu);
        let acc_d = b0 * x0 + b1 * x1 + b2 * x2 + b3 * x3;
        let acc_s = x0 + x1 + x2 + x3;
        thread_acc += scales[row_sb + g] * acc_d + biases[row_sb + g] * acc_s;
        w_idx += WORKGROUP_SIZE;
    }

//!if SUBGROUP
    let total = wg_reduce_sum(thread_acc, row.tid, lane_id, sg_size);
//!else
    let total = wg_reduce_sum(thread_acc, row.tid);
//!endif

    if (row.tid == 0u && row.valid_row) {
//!if WITH_BIAS
        store_affine8_out(y_base + row.out_row, total + proj_bias[row.out_row], accumulate);
//!else
        store_affine8_out(y_base + row.out_row, total, accumulate);
//!endif
    }
}

//!endif
