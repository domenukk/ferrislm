/*! ---
name: l192b_nested_shared_array_and_struct
description: "Compute shader sharing nested 2D array<array<f32, 8>, 8> and struct TilePair across var<storage>, var<workgroup>, and function locals."
--- */
struct TilePair {
    lo: f32,
    hi: f32,
}

struct MatrixStorage {
    grid: array<array<f32, 8>, 8>,
    pairs: array<TilePair, 64>,
}

@group(0) @binding(0) var<storage, read> src_mat: MatrixStorage;
@group(0) @binding(1) var<storage, read_write> dst_mat: MatrixStorage;

var<workgroup> sh_grid: array<array<f32, 8>, 8>;
var<workgroup> sh_pairs: array<TilePair, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let row = tid >> 3u;
    let col = tid & 7u;

    sh_grid[row][col] = src_mat.grid[row][col];
    sh_pairs[tid] = src_mat.pairs[tid];
    workgroupBarrier();

    var local_acc: array<f32, 2>;
    let swapped = sh_pairs[63u - tid];
    local_acc[0u] = sh_grid[col][row] + swapped.lo;
    local_acc[1u] = swapped.hi * 0.5;

    dst_mat.grid[row][col] = local_acc[0u];
    dst_mat.pairs[tid] = TilePair(local_acc[0u], local_acc[1u]);
}
