/*! ---
name: backward_wave1
description: "Wave 1 training backward and optimizer kernels (qmm_transposed_4bit with workgroup tile transpose, rmsnorm_backward, rmsnorm_gated_backward, l2norm_backward, rope_backward, mrope_backward, swiglu_backward, silu_backward, gelu_backward, gqa_q_gate_backward, fused_kda_gate_backward, adamw_step, global_norm_sq)"
params:
  - WORKGROUP_SIZE = u32
  - TILE_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64, TILE_SIZE: 16 }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = f32

struct Wave1BackwardParams {
    dim0: u32,
    dim1: u32,
    dim2: u32,
    flags: u32,
    scalar0: f32,
    scalar1: f32,
    scalar2: f32,
    scalar3: f32,
}

var<push_constant> params: Wave1BackwardParams;

@group(0) @binding(0) var<storage, read> buf_in0: array<f32>;
@group(0) @binding(1) var<storage, read> buf_in1: array<f32>;
@group(0) @binding(2) var<storage, read> buf_in2: array<f32>;
@group(0) @binding(3) var<storage, read> buf_u32: array<u32>;
@group(0) @binding(4) var<storage, read_write> buf_out0: array<f32>;
@group(0) @binding(5) var<storage, read_write> buf_out1: array<f32>;
@group(0) @binding(6) var<storage, read_write> buf_out2: array<f32>;

// Shared memory tiles for `qmm_transposed_4bit_kernel` (TILE_SIZE x TILE_SIZE elements).
// Dequantizes a [TILE_OUT, TILE_IN] block of packed 4-bit weights and stores it transposed
// at `w_tile_transposed[tx * TILE_SIZE + ty]` so coalesced row-wise nibble unpacking feeds
// column-wise transposed accumulation without materializing W^T in global memory.
var<workgroup> w_tile_transposed: array<f32, TILE_SIZE * TILE_SIZE>;
var<workgroup> dy_tile: array<f32, TILE_SIZE * TILE_SIZE>;

fn unpack_nibble_f32(word: u32, nibble_idx: u32) -> f32 {
    let shift = nibble_idx * 4u;
    return f32((word >> shift) & 0xFu);
}

// 1. Transposed 4-bit Affine Matmul (`qmv_transposed_4bit` / `qmm_transposed_4bit`):
// Computes `dx[b, col] = sum_{row=0..out_features-1} dy[b, row] * W_deq[row, col]`
// where `W_q` (`buf_u32`) is `[out_features, in_features / 8]`,
// `scales` (`buf_in1`) is `[out_features, in_features / group_size]`,
// `biases` (`buf_in2`) is `[out_features, in_features / group_size]`,
// `dy` (`buf_in0`) is `[batch, out_features]`,
// `dx` (`buf_out0`) is `[batch, in_features]`.
// `params.dim0 = batch`, `params.dim1 = out_features`, `params.dim2 = in_features`, `params.flags = group_size`.
@compute @workgroup_size(TILE_SIZE, TILE_SIZE, 1)
fn qmm_transposed_4bit_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let batch_row = wid.y * TILE_SIZE + ty;
    let in_col = wid.x * TILE_SIZE + tx;

    let batch = params.dim0;
    let out_features = params.dim1;
    let in_features = params.dim2;
    let group_size = max(params.flags, 1u);
    let words_per_row = in_features / 8u;
    let groups_per_row = in_features / group_size;

    var acc: f32 = 0.0f;
    let num_out_tiles = (out_features + TILE_SIZE - 1u) / TILE_SIZE;

    for (var t: u32 = 0u; t < num_out_tiles; t = t + 1u) {
        let out_row = t * TILE_SIZE + ty;

        // Thread (tx, ty) loads dy[batch_row, t * TILE_SIZE + tx]
        let dy_col = t * TILE_SIZE + tx;
        if (batch_row < batch && dy_col < out_features) {
            dy_tile[ty * TILE_SIZE + tx] = buf_in0[batch_row * out_features + dy_col];
        } else {
            dy_tile[ty * TILE_SIZE + tx] = 0.0f;
        }

        // Thread (tx, ty) dequantizes W[out_row, in_col] (coalesced along in_col = wid.x * TILE_SIZE + tx)
        // and writes to transposed workgroup location w_tile_transposed[ty * TILE_SIZE + tx] = W[out_row, in_col].
        var w_deq: f32 = 0.0f;
        if (out_row < out_features && in_col < in_features) {
            let word_idx = out_row * words_per_row + (in_col / 8u);
            let nibble_idx = in_col % 8u;
            let q_val = unpack_nibble_f32(buf_u32[word_idx], nibble_idx);
            let group_idx = out_row * groups_per_row + (in_col / group_size);
            w_deq = q_val * buf_in1[group_idx] + buf_in2[group_idx];
        }
        w_tile_transposed[ty * TILE_SIZE + tx] = w_deq;

        workgroupBarrier();

        for (var k: u32 = 0u; k < TILE_SIZE; k = k + 1u) {
            acc = acc + dy_tile[ty * TILE_SIZE + k] * w_tile_transposed[k * TILE_SIZE + tx];
        }

        workgroupBarrier();
    }

    if (batch_row < batch && in_col < in_features) {
        buf_out0[batch_row * in_features + in_col] = acc;
    }
}

// 2. RMSNorm Backward (`rmsnorm_backward_kernel`) and Gated RMSNorm Backward (`rmsnorm_gated_backward_kernel`):
// `params.dim0 = num_tokens`, `params.dim1 = hidden_dim`, `params.flags`:
//   0u = standard RMSNorm backward (`buf_in0 = x`, `buf_in1 = weight`, `buf_in2 = dy`, `buf_out0 = dx`, `buf_out1 = dw`)
//   1u = gated RMSNorm (sigmoid gate: `buf_in0 = x`, `buf_in1 = weight`, `buf_in2 = dy`, `buf_out2 = gate_raw`, `buf_out0 = dx`, `buf_out1 = dw`)
//   2u = gated RMSNorm (SiLU gate: `buf_in0 = x`, `buf_in1 = weight`, `buf_in2 = dy`, `buf_out2 = gate_raw`, `buf_out0 = dx`, `buf_out1 = dw`)
//   3u = L2Norm backward (`buf_in0 = x`, `buf_in2 = dy`, `buf_out0 = dx`)
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn norm_backward_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let token_idx = gid.x;
    let num_tokens = params.dim0;
    let hidden_dim = params.dim1;
    let mode = params.flags;
    let eps = params.scalar0;

    if (token_idx < num_tokens) {
        let base = token_idx * hidden_dim;
        var sum_sq: f32 = 0.0f;
        for (var i: u32 = 0u; i < hidden_dim; i = i + 1u) {
            let xv = buf_in0[base + i];
            sum_sq = sum_sq + xv * xv;
        }

        if (mode == 3u) {
            // L2Norm backward: y = x / sqrt(sum(x^2) + eps)
            let inv_norm = 1.0f / sqrt(sum_sq + eps);
            let inv_norm3 = inv_norm * inv_norm * inv_norm;
            var dot_dy_x: f32 = 0.0f;
            for (var i: u32 = 0u; i < hidden_dim; i = i + 1u) {
                dot_dy_x = dot_dy_x + buf_in2[base + i] * buf_in0[base + i];
            }
            for (var i: u32 = 0u; i < hidden_dim; i = i + 1u) {
                let xv = buf_in0[base + i];
                let dyv = buf_in2[base + i];
                buf_out0[base + i] = inv_norm * dyv - xv * inv_norm3 * dot_dy_x;
            }
            return;
        }

        let inv_rms = 1.0f / sqrt(sum_sq / f32(hidden_dim) + eps);
        var dot_du_w_x: f32 = 0.0f;
        for (var i: u32 = 0u; i < hidden_dim; i = i + 1u) {
            let xv = buf_in0[base + i];
            let wv = buf_in1[i];
            let dyv = buf_in2[base + i];
            var gate_val: f32 = 1.0f;
            if (mode == 1u) {
                gate_val = sigmoid_f32(buf_out2[base + i]);
            } else if (mode == 2u) {
                gate_val = silu_f32(buf_out2[base + i]);
            }
            let du = dyv * gate_val;
            dot_du_w_x = dot_du_w_x + du * wv * xv;
        }

        let c_factor = (inv_rms * inv_rms * inv_rms) / f32(hidden_dim) * dot_du_w_x;
        for (var i: u32 = 0u; i < hidden_dim; i = i + 1u) {
            let xv = buf_in0[base + i];
            let wv = buf_in1[i];
            let dyv = buf_in2[base + i];
            var gate_val: f32 = 1.0f;
            if (mode == 1u) {
                let z = buf_out2[base + i];
                let sig = sigmoid_f32(z);
                gate_val = sig;
                let u_val = xv * inv_rms * wv;
                buf_out2[base + i] = dyv * u_val * sig * (1.0f - sig);
            } else if (mode == 2u) {
                let z = buf_out2[base + i];
                gate_val = silu_f32(z);
                let u_val = xv * inv_rms * wv;
                buf_out2[base + i] = dyv * u_val * dsilu_f32(z);
            }
            let du = dyv * gate_val;
            buf_out0[base + i] = inv_rms * du * wv - xv * c_factor;
        }
    }
}

// Weight gradient reduction across tokens for RMSNorm / Gated RMSNorm:
// One thread per feature index `i in 0..hidden_dim`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn norm_weight_grad_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let col = gid.x;
    let num_tokens = params.dim0;
    let hidden_dim = params.dim1;
    let mode = params.flags;
    let eps = params.scalar0;

    if (col >= hidden_dim) {
        return;
    }

    var dw_acc: f32 = 0.0f;
    for (var t: u32 = 0u; t < num_tokens; t = t + 1u) {
        let base = t * hidden_dim;
        var sum_sq: f32 = 0.0f;
        for (var j: u32 = 0u; j < hidden_dim; j = j + 1u) {
            let xv = buf_in0[base + j];
            sum_sq = sum_sq + xv * xv;
        }
        let inv_rms = 1.0f / sqrt(sum_sq / f32(hidden_dim) + eps);
        let xv = buf_in0[base + col];
        let dyv = buf_in2[base + col];
        var gate_val: f32 = 1.0f;
        if (mode == 1u) {
            gate_val = sigmoid_f32(buf_in1[base + col]);
        } else if (mode == 2u) {
            gate_val = silu_f32(buf_in1[base + col]);
        }
        dw_acc = dw_acc + dyv * gate_val * xv * inv_rms;
    }
    buf_out1[col] = dw_acc;
}

// 3. RoPE & M-RoPE Backward (`rope_backward_kernel`):
// Inverse orthogonal rotation by `-angle` (`cos * dy0 + sin * dy1`, `-sin * dy0 + cos * dy1`).
// `params.dim0 = total_tokens`, `params.dim1 = num_heads`, `params.dim2 = head_dim`,
// `params.flags`: bit 0 = NeoX (1) vs Interleaved (0); bit 1 = M-RoPE 3D positions in `buf_u32` (`[3, total_tokens]`);
// bits 8..15 = `rotary_dim`; bits 16..23 = `sec0`; bits 24..31 = `sec1`.
// `params.scalar0 = theta`, `params.scalar1 = f32(pos_offset)`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn rope_backward_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let idx = gid.x;
    let total_tokens = params.dim0;
    let num_heads = params.dim1;
    let head_dim = params.dim2;
    let total_heads = total_tokens * num_heads;

    if (idx >= total_heads) {
        return;
    }

    let token_idx = idx / num_heads;
    let is_neox = (params.flags & 1u) != 0u;
    let is_mrope = (params.flags & 2u) != 0u;
    let rotary_dim = (params.flags >> 8u) & 0xFFu;
    let sec0 = (params.flags >> 16u) & 0xFFu;
    let sec1 = (params.flags >> 24u) & 0xFFu;
    let half_rot = rotary_dim / 2u;
    let theta = params.scalar0;
    let pos_offset = u32(params.scalar1);

    let head_base = idx * head_dim;
    for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
        buf_out0[head_base + d] = buf_in0[head_base + d];
    }

    for (var p: u32 = 0u; p < half_rot; p = p + 1u) {
        var pos_val: f32 = f32(pos_offset + token_idx);
        if (is_mrope) {
            var plane: u32 = 0u;
            if (p >= sec0 + sec1) {
                plane = 2u;
            } else if (p >= sec0) {
                plane = 1u;
            }
            pos_val = f32(buf_u32[plane * total_tokens + token_idx]);
        }
        let exponent = f32(2u * p) / f32(rotary_dim);
        let inv_freq = pow(theta, -exponent);
        let angle = pos_val * inv_freq;
        let c = cos(angle);
        let s = sin(angle);

        if (is_neox) {
            let i0 = head_base + p;
            let i1 = head_base + p + half_rot;
            let dy0 = buf_in0[i0];
            let dy1 = buf_in0[i1];
            buf_out0[i0] = dy0 * c + dy1 * s;
            buf_out0[i1] = -dy0 * s + dy1 * c;
        } else {
            let rot_start = head_dim - rotary_dim;
            let i0 = head_base + rot_start + 2u * p;
            let i1 = i0 + 1u;
            let dy0 = buf_in0[i0];
            let dy1 = buf_in0[i1];
            buf_out0[i0] = dy0 * c + dy1 * s;
            buf_out0[i1] = -dy0 * s + dy1 * c;
        }
    }
}

// 4. Activations (`swiglu_backward`, `silu_backward`, `gelu_backward`) and `gqa_q_gate_backward`:
// `params.dim0 = n_elements`, `params.flags`:
//   0u = swiglu_backward (`buf_in0 = gate`, `buf_in1 = up`, `buf_in2 = dy` -> `buf_out0 = dgate`, `buf_out1 = dup`)
//   1u = silu_backward (`buf_in0 = x`, `buf_in2 = dy` -> `buf_out0 = dx`)
//   2u = gelu_backward (`buf_in0 = x`, `buf_in2 = dy` -> `buf_out0 = dx`)
//   3u = gqa_q_gate_backward (`params.dim0 = num_tokens`, `params.dim1 = q_dim`,
//         `buf_in0 = qg [num_tokens, 2*q_dim]`, `buf_in1 = attn_out [num_tokens, q_dim]`,
//         `buf_in2 = dy [num_tokens, q_dim]`, `buf_out2 = dq_post [num_tokens, q_dim]`
//         -> `buf_out0 = d_attn_out [num_tokens, q_dim]`, `buf_out1 = d_qg [num_tokens, 2*q_dim]`)
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn activation_backward_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let idx = gid.x;
    let mode = params.flags;

    if (mode == 3u) {
        let num_tokens = params.dim0;
        let q_dim = params.dim1;
        let total = num_tokens * q_dim;
        if (idx >= total) {
            return;
        }
        let t = idx / q_dim;
        let d = idx % q_dim;
        let qg_gate_idx = t * (2u * q_dim) + q_dim + d;
        let qg_q_idx = t * (2u * q_dim) + d;
        let gate_raw = buf_in0[qg_gate_idx];
        let sig = sigmoid_f32(gate_raw);
        let attn_val = buf_in1[idx];
        let dy_val = buf_in2[idx];
        buf_out0[idx] = dy_val * sig;
        buf_out1[qg_q_idx] = buf_out2[idx];
        buf_out1[qg_gate_idx] = dy_val * attn_val * sig * (1.0f - sig);
        return;
    }

    if (idx >= params.dim0) {
        return;
    }

    let x = buf_in0[idx];
    let dy = buf_in2[idx];
    if (mode == 0u) {
        let up = buf_in1[idx];
        buf_out0[idx] = dy * up * dsilu_f32(x);
        buf_out1[idx] = dy * silu_f32(x);
    } else if (mode == 1u) {
        buf_out0[idx] = dy * dsilu_f32(x);
    } else {
        let k_sqrt_2_over_pi = 0.7978845608f;
        let c_coeff = 0.044715f;
        let x2 = x * x;
        let u = k_sqrt_2_over_pi * (x + c_coeff * x * x2);
        let t = tanh(u);
        let du_dx = k_sqrt_2_over_pi * (1.0f + 3.0f * c_coeff * x2);
        let dgelu = 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du_dx;
        buf_out0[idx] = dy * dgelu;
    }
}

// 5. Fused KDA Gate Backward (`fused_kda_gate_backward_kernel`):
// Computes per-(token, head, dim) intermediate gradient `d_g_pre` (`buf_out0`) and `d_b_proj` (`buf_out1`).
// `params.dim0 = seq_len`, `params.dim1 = num_heads`, `params.dim2 = head_dim`,
// `params.flags = use_softplus`, `params.scalar0 = lower_bound`.
// `buf_in0 = f_raw [seq_len, H*D]`, `buf_in1 = dt_bias [H*D]`, `buf_in2 = d_alpha [seq_len, H*D]`,
// `buf_out2 = a_log [H]` (first H elements) + `b_proj [seq_len, H]` + `d_beta [seq_len, H]`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn fused_kda_gate_backward_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let idx = gid.x;
    let seq_len = params.dim0;
    let num_heads = params.dim1;
    let head_dim = params.dim2;
    let hd = num_heads * head_dim;
    let total = seq_len * hd;

    if (idx >= total) {
        return;
    }

    let t = idx / hd;
    let rem = idx % hd;
    let h = rem / head_dim;

    let a_log_val = buf_out2[h];
    let a = exp(a_log_val);
    let g_pre = buf_in0[idx] + buf_in1[rem];
    let d_alpha = buf_in2[idx];

    var g_log: f32 = 0.0f;
    var dg_log_dg_pre: f32 = 0.0f;
    var dg_log_da_log: f32 = 0.0f;

    if (params.flags != 0u) {
        var sp: f32 = g_pre;
        if (g_pre <= 20.0f) {
            sp = log(1.0f + exp(g_pre));
        }
        let sig_g = sigmoid_f32(g_pre);
        g_log = -a * sp;
        dg_log_dg_pre = -a * sig_g;
        dg_log_da_log = -a * sp;
    } else {
        let z = a * g_pre;
        let sig_z = sigmoid_f32(z);
        let dsig_z = sig_z * (1.0f - sig_z);
        g_log = params.scalar0 * sig_z;
        dg_log_dg_pre = params.scalar0 * dsig_z * a;
        dg_log_da_log = params.scalar0 * dsig_z * z;
    }

    let alpha_val = exp(g_log);
    let d_g_log = d_alpha * alpha_val;
    buf_out0[idx] = d_g_log * dg_log_dg_pre;
    buf_out1[idx] = d_g_log * dg_log_da_log;

    if ((rem % head_dim) == 0u) {
        let b_idx = num_heads + t * num_heads + h;
        let d_beta_idx = num_heads + seq_len * num_heads + t * num_heads + h;
        let b_val = buf_out2[b_idx];
        let d_beta_val = buf_out2[d_beta_idx];
        let sig_b = sigmoid_f32(b_val);
        buf_out2[b_idx] = d_beta_val * sig_b * (1.0f - sig_b);
    }
}

// 6. AdamW Fused Step & Elementwise Squared Norm (`adamw_and_norm_kernel`):
// `params.flags == 0u`: AdamW update on `params.dim0` elements:
//   `buf_in0 = grads`, `buf_out0 = params`, `buf_out1 = m`, `buf_out2 = v`
//   `params.scalar0 = lr`, `params.scalar1 = beta1`, `params.scalar2 = beta2`, `params.scalar3 = eps`,
//   `buf_in1[0] = weight_decay`, `buf_in1[1] = bias_corr1`, `buf_in1[2] = bias_corr2`, `buf_in1[3] = grad_scale`.
// `params.flags == 1u`: Per-element squared value `buf_out0[idx] = buf_in0[idx] * buf_in0[idx]`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn adamw_and_norm_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let idx = gid.x;
    if (idx >= params.dim0) {
        return;
    }
    if (params.flags == 1u) {
        let g = buf_in0[idx];
        buf_out0[idx] = g * g;
        return;
    }

    let lr = params.scalar0;
    let beta1 = params.scalar1;
    let beta2 = params.scalar2;
    let eps = params.scalar3;
    let weight_decay = buf_in1[0];
    let bc1 = buf_in1[1];
    let bc2 = buf_in1[2];
    let grad_scale = buf_in1[3];

    let g = buf_in0[idx] * grad_scale;
    let p_old = buf_out0[idx];
    let m_new = beta1 * buf_out1[idx] + (1.0f - beta1) * g;
    let v_new = beta2 * buf_out2[idx] + (1.0f - beta2) * g * g;
    buf_out1[idx] = m_new;
    buf_out2[idx] = v_new;

    let m_hat = m_new / bc1;
    let v_hat = v_new / bc2;
    let p_decayed = p_old * (1.0f - lr * weight_decay);
    buf_out0[idx] = p_decayed - lr * (m_hat / (sqrt(v_hat) + eps));
}
