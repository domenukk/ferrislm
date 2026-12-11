/*! ---
name: gemm_f32
description: "General dense matrix multiplication C = alpha * op(A) @ op(B) + beta * C (op in {NN, NT, TN}) with arbitrary (M, N, K) ragged bounds checks for ferrisLM"
types:
  - Scalar = enum(f32, f16)
params:
  - TILE_M = u32
  - TILE_N = u32
  - TILE_K = u32
test-matrix:
  - { Scalar: f32, TILE_M: 16, TILE_N: 16, TILE_K: 16 }
  - { Scalar: f16, TILE_M: 16, TILE_N: 16, TILE_K: 16 }
--- */

struct GemmF32Params {
    m: u32,
    n: u32,
    k: u32,
    layout_mode: u32, // 0u = NN (A:[M,K], B:[K,N]), 1u = NT (A:[M,K], B:[N,K]), 2u = TN (A:[K,M], B:[K,N])
    alpha: f32,
    beta: f32,
}

var<push_constant> params: GemmF32Params;

@group(0) @binding(0) var<storage, read> mat_a: array<Scalar>;
@group(0) @binding(1) var<storage, read> mat_b: array<Scalar>;
@group(0) @binding(2) var<storage, read_write> mat_c: array<Scalar>;

var<workgroup> tile_a: array<f32, TILE_M * TILE_K>;
var<workgroup> tile_b: array<f32, TILE_K * TILE_N>;

@compute @workgroup_size(TILE_N, TILE_M, 1)
fn gemm_f32_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let row = wid.y * TILE_M + ty;
    let col = wid.x * TILE_N + tx;

    var acc: f32 = 0.0f;
    let num_k_tiles = (params.k + TILE_K - 1u) / TILE_K;

    for (var tile_idx: u32 = 0u; tile_idx < num_k_tiles; tile_idx = tile_idx + 1u) {
        let k_base = tile_idx * TILE_K;
        let k_col = k_base + tx;
        let k_row = k_base + ty;

        var a_val: f32 = 0.0f;
        if (row < params.m && k_col < params.k) {
            if (params.layout_mode == 2u) {
                // TN: A is stored row-major [K, M], so op(A)[row, k_col] = A[k_col, row]
                a_val = f32(mat_a[k_col * params.m + row]);
            } else {
                // NN or NT: A is stored row-major [M, K], so op(A)[row, k_col] = A[row, k_col]
                a_val = f32(mat_a[row * params.k + k_col]);
            }
        }
        tile_a[ty * TILE_K + tx] = a_val;

        var b_val: f32 = 0.0f;
        if (k_row < params.k && col < params.n) {
            if (params.layout_mode == 1u) {
                // NT: B is stored row-major [N, K], so op(B)[k_row, col] = B[col, k_row]
                b_val = f32(mat_b[col * params.k + k_row]);
            } else {
                // NN or TN: B is stored row-major [K, N], so op(B)[k_row, col] = B[k_row, col]
                b_val = f32(mat_b[k_row * params.n + col]);
            }
        }
        tile_b[ty * TILE_N + tx] = b_val;

        workgroupBarrier();

        for (var kk: u32 = 0u; kk < TILE_K; kk = kk + 1u) {
            acc = acc + tile_a[ty * TILE_K + kk] * tile_b[kk * TILE_N + tx];
        }

        workgroupBarrier();
    }

    if (row < params.m && col < params.n) {
        let c_idx = row * params.n + col;
        var out_val: f32 = params.alpha * acc;
        if (params.beta != 0.0f) {
            out_val = out_val + params.beta * f32(mat_c[c_idx]);
        }
        mat_c[c_idx] = Scalar(out_val);
    }
}
