/*! ---
name: gigachat_ops
description: "GigaChat4, mHC, and gpt-oss elementwise and routed-expert helper kernels with dense 0..N-1 per-layout bindings, NaN-preserving clamps, overflow-safe grid wrapping, and register-preloaded mHC streams: clamped SwiGLU (LAYOUT 0), scaled sigmoid multiply (LAYOUT 1), N-stream mHC stream mix (LAYOUT 2), gate/up pre-clamp for fused swiglu_down_proj (LAYOUT 3), OAI SwiGLU (LAYOUT 4), and routed per-expert bias add (LAYOUT 5)."
params:
  - WORKGROUP_SIZE = u32
  - LAYOUT = u32
test-matrix:
  - { WORKGROUP_SIZE: 256, LAYOUT: 0 }
  - { WORKGROUP_SIZE: 256, LAYOUT: 1 }
  - { WORKGROUP_SIZE: 256, LAYOUT: 2 }
  - { WORKGROUP_SIZE: 256, LAYOUT: 3 }
  - { WORKGROUP_SIZE: 256, LAYOUT: 4 }
  - { WORKGROUP_SIZE: 256, LAYOUT: 5 }
--- */

//!include "./include/swiglu_clamp.tmpl.wgsl"

const GC_INVALID_ELEM: u32 = 0xFFFFFFFFu;

fn gc_sigmoid_f32(x: f32) -> f32 {
    let clamped = swiglu_clamp_range(x, -SWIGLU_CLAMP_SIGMOID_LIMIT, SWIGLU_CLAMP_SIGMOID_LIMIT);
    return 1.0 / (1.0 + exp(-clamped));
}

fn gc_div_ceil_wg(num_elements: u32) -> u32 {
    return (num_elements / WORKGROUP_SIZE)
        + select(0u, 1u, (num_elements % WORKGROUP_SIZE) != 0u);
}

fn gc_grid_elem(num_elements: u32, grid_stride_x: u32, tid: u32, wid: vec3<u32>) -> u32 {
    let max_wgs = gc_div_ceil_wg(num_elements);
    let stride_x = select(1u, grid_stride_x, grid_stride_x > 0u);
    if (wid.x >= stride_x || wid.y > (max_wgs / stride_x)) {
        return GC_INVALID_ELEM;
    }
    let wg_linear = wid.y * stride_x + wid.x;
    if (wg_linear >= max_wgs) {
        return GC_INVALID_ELEM;
    }
    let base = wg_linear * WORKGROUP_SIZE;
    if (tid >= num_elements - base) {
        return GC_INVALID_ELEM;
    }
    return base + tid;
}

//!if LAYOUT == 0
/// 16-byte WebGPU-aligned push constants matching `ClampedSwigluParams`.
struct ClampedSwigluParams {
    num_elements: u32,
    limit: f32,
    grid_stride_x: u32,
    reserved: u32,
}

var<push_constant> params: ClampedSwigluParams;

@group(0) @binding(0) var<storage, read> in_gate: array<f32>;
@group(0) @binding(1) var<storage, read> in_up: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_y: array<f32>;

/// NaN-preserving clamped `SwiGLU`: when `limit > 0`, `gate = min(in_gate, limit)` and
/// `up = clamp(in_up, -limit, limit)`, then `out_y[i] = silu(gate) * up`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn clamped_swiglu_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let elem = gc_grid_elem(params.num_elements, params.grid_stride_x, tid, wid);
    if (elem != GC_INVALID_ELEM) {
        out_y[elem] = clamped_swiglu_eval_f32(in_gate[elem], in_up[elem], params.limit);
    }
}
//!elif LAYOUT == 1
/// 16-byte WebGPU-aligned push constants matching `MulSigmoidParams`.
struct MulSigmoidParams {
    num_elements: u32,
    scale: f32,
    grid_stride_x: u32,
    reserved: u32,
}

var<push_constant> params: MulSigmoidParams;

@group(0) @binding(0) var<storage, read> in_x: array<f32>;
@group(0) @binding(1) var<storage, read> in_gate: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_y: array<f32>;

/// Elementwise `out_y[i] = in_x[i] * sigmoid(in_gate[i]) * scale`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn mul_sigmoid_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let elem = gc_grid_elem(params.num_elements, params.grid_stride_x, tid, wid);
    if (elem != GC_INVALID_ELEM) {
        out_y[elem] = in_x[elem] * gc_sigmoid_f32(in_gate[elem]) * params.scale;
    }
}
//!elif LAYOUT == 2
/// 16-byte WebGPU-aligned push constants matching `MhcStreamMixParams`.
struct MhcStreamMixParams {
    dim: u32,
    num_streams: u32,
    mode: u32,
    reserved: u32,
}

var<push_constant> params: MhcStreamMixParams;

@group(0) @binding(0) var<storage, read> in_streams: array<f32>;
@group(0) @binding(1) var<storage, read> in_branch: array<f32>;
@group(0) @binding(2) var<storage, read> coeffs: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

const MHC_MAX_STREAMS: u32 = 8u;
const MHC_MODE_PRE_READ: u32 = 0u;

/// General `N`-stream (`N <= 8`) `mHC` stream mixer with `coeffs = [h_pre(N), h_post(N), h_res(N*N)]`.
/// - `mode == 0`: `out_buf[j] = sum_{s=0..N-1} h_pre[s] * in_streams[s * dim + j]`
/// - `mode == 1`: `out_buf[t * dim + j] = sum_{s=0..N-1} h_res[t * N + s] * in_streams[s * dim + j] + h_post[t] * in_branch[j]`
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn mhc_stream_mix_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let dim = params.dim;
    let n_streams = min(params.num_streams, MHC_MAX_STREAMS);
    let max_wgs = gc_div_ceil_wg(dim);
    if (n_streams == 0u || wid.x >= max_wgs) {
        return;
    }
    let base = wid.x * WORKGROUP_SIZE;
    if (tid >= dim - base) {
        return;
    }
    let col = base + tid;

    if (params.mode == MHC_MODE_PRE_READ) {
        var branch_acc: f32 = 0.0;
        for (var s: u32 = 0u; s < n_streams; s = s + 1u) {
            branch_acc = fma(coeffs[s], in_streams[s * dim + col], branch_acc);
        }
        out_buf[col] = branch_acc;
    } else {
        var s_vals: array<f32, MHC_MAX_STREAMS>;
        for (var s: u32 = 0u; s < n_streams; s = s + 1u) {
            s_vals[s] = in_streams[s * dim + col];
        }
        let branch_val = in_branch[col];
        let post_off = n_streams;
        let res_off = 2u * n_streams;
        for (var dst_s: u32 = 0u; dst_s < n_streams; dst_s = dst_s + 1u) {
            var mix_acc = coeffs[post_off + dst_s] * branch_val;
            let row_off = res_off + dst_s * n_streams;
            for (var src_s: u32 = 0u; src_s < n_streams; src_s = src_s + 1u) {
                mix_acc = fma(coeffs[row_off + src_s], s_vals[src_s], mix_acc);
            }
            out_buf[dst_s * dim + col] = mix_acc;
        }
    }
}
//!elif LAYOUT == 3
/// 16-byte WebGPU-aligned push constants matching `ClampedSwigluParams`.
struct ClampGateUpParams {
    num_elements: u32,
    limit: f32,
    grid_stride_x: u32,
    reserved: u32,
}

var<push_constant> params: ClampGateUpParams;

@group(0) @binding(0) var<storage, read> in_gate: array<f32>;
@group(0) @binding(1) var<storage, read> in_up: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_gate: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_up: array<f32>;

/// NaN-preserving pre-clamp of routed `(gate, up)` tensors into distinct non-aliasing scratch buffers.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn clamp_gate_up_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let elem = gc_grid_elem(params.num_elements, params.grid_stride_x, tid, wid);
    if (elem != GC_INVALID_ELEM) {
        let lim = params.limit;
        let clamp_enabled = lim > 0.0;
        let safe_lim = max(lim, 0.0);
        let raw_gate = in_gate[elem];
        let raw_up = in_up[elem];
        out_gate[elem] = select(
            raw_gate,
            swiglu_clamp_range(raw_gate, -SWIGLU_CLAMP_SIGMOID_LIMIT, safe_lim),
            clamp_enabled,
        );
        out_up[elem] = select(
            raw_up,
            swiglu_clamp_range(raw_up, -safe_lim, safe_lim),
            clamp_enabled,
        );
    }
}
//!elif LAYOUT == 4
/// 16-byte WebGPU-aligned push constants matching `OaiSwigluParams`.
struct OaiSwigluParams {
    num_elements: u32,
    limit: f32,
    alpha: f32,
    grid_stride_x: u32,
}

var<push_constant> params: OaiSwigluParams;

@group(0) @binding(0) var<storage, read> in_gate: array<f32>;
@group(0) @binding(1) var<storage, read> in_up: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_y: array<f32>;

/// OpenAI `gpt-oss` SwiGLU: `g = min(in_gate, limit)`, `u = clamp(in_up, -limit, limit)`,
/// `out_y[i] = (g * sigmoid(alpha * g)) * (u + 1.0)`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn oai_swiglu_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let elem = gc_grid_elem(params.num_elements, params.grid_stride_x, tid, wid);
    if (elem != GC_INVALID_ELEM) {
        out_y[elem] = oai_swiglu_eval_f32(in_gate[elem], in_up[elem], params.alpha, params.limit);
    }
}
//!else
/// 16-byte WebGPU-aligned push constants matching `AddRoutedExpertBiasParams`.
struct AddRoutedExpertBiasParams {
    out_features: u32,
    top_k: u32,
    num_experts: u32,
    reserved: u32,
}

var<push_constant> params: AddRoutedExpertBiasParams;

@group(0) @binding(0) var<storage, read> bias_rows: array<f32>;
@group(0) @binding(1) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> inout_y: array<f32>;

/// Adds per-expert bias rows `bias_rows[expert_indices[k], feat]` into `inout_y[k, feat]` in place.
/// Skips duplicate-padded slots (`k > 0 && exp_idx == expert_indices[0]`) and out-of-range IDs.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn add_routed_expert_bias_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let k_idx = wid.y;
    let feat = wid.x * WORKGROUP_SIZE + tid;
    if (k_idx >= params.top_k || feat >= params.out_features) {
        return;
    }
    let idx_len = arrayLength(&expert_indices);
    if (k_idx >= idx_len) {
        return;
    }
    let exp_idx = expert_indices[k_idx];
    let is_dup = (k_idx > 0u) && (exp_idx == expert_indices[0u]);
    if (!is_dup && exp_idx < params.num_experts) {
        let out_idx = k_idx * params.out_features + feat;
        let bias_idx = exp_idx * params.out_features + feat;
        if (out_idx < arrayLength(&inout_y) && bias_idx < arrayLength(&bias_rows)) {
            inout_y[out_idx] = inout_y[out_idx] + bias_rows[bias_idx];
        }
    }
}
//!endif
