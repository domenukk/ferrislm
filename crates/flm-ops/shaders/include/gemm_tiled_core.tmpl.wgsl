/*! ---
name: gemm_tiled_core
description: "Shared top-level tile staging, int4 affine nibble dequantization, 4-wide register FMA, and masked output store helpers for gemm_4bit_tiled* kernels (L180.C / Golden Rule 19). Contract: the including module declares params: GemmParams, in_a: array<Scalar>, w_q: array<u32>, out_c: array<Scalar>, and fn gemm_load_sb(grp: u32) -> vec2<f32>."
types:
  - Scalar = enum(f32, f16)
params:
  - QUANT_GROUP_SIZE = u32
  - NIBBLES_PER_WORD = u32
--- */

const GEMM_N_COLS_MASK: u32 = 0x7FFFFFFFu;
const GEMM_ACCUMULATE_FLAG: u32 = 0x80000000u;

/// Reduction slice staged per iteration (`QUANT_GROUP_SIZE / 2` for `group_size = 64`).
const RB_K: u32 = 32u;
/// Threads per register-blocked tiled GEMM workgroup.
const RB_THREADS: u32 = 128u;
/// Output columns accumulated per thread.
const RB_COLS_PER_THREAD: u32 = 4u;

const RB_M32: u32 = 32u;
const RB_M16: u32 = 16u;
const RB_M24: u32 = 24u;
const RB_M48: u32 = 48u;

const RB_W64_N: u32 = 64u;
const RB_W32_N: u32 = 32u;

/// Shared-memory row strides padded by +1 element to eliminate 32-bank conflicts.
const RB_A32_STRIDE: u32 = 33u;
const RB_A16_STRIDE: u32 = 17u;
const RB_A24_STRIDE: u32 = 25u;
const RB_A48_STRIDE: u32 = 49u;
const RB_W64_STRIDE: u32 = 65u;
const RB_W32_STRIDE: u32 = 33u;

/// Transposed `A` slices `[RB_K][M + 1]` (each entry point touches only its own tile buffer).
var<workgroup> rb_a32: array<f32, 1056>;
var<workgroup> rb_a16: array<f32, 544>;
var<workgroup> rb_a24: array<f32, 800>;
var<workgroup> rb_a48: array<f32, 1568>;

/// Transposed dequantized `W` slices `[RB_K][N + 1]` (`rb_w64` shared by M16/M24/M32, `rb_w32` by M48).
var<workgroup> rb_w64: array<f32, 2080>;
var<workgroup> rb_w32: array<f32, 1056>;

struct GemmTileAcc {
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    r3: vec4<f32>,
}

fn gemm_zero_acc() -> GemmTileAcc {
    return GemmTileAcc(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
}

/// Reads 4 contiguous `A` elements at `(gm, k_off..k_off+4)`, zero-padding out-of-range rows.
fn gemm_read_a4(gm: u32, k_off: u32) -> vec4<f32> {
    if (gm < params.m) {
        let off = gm * params.k + k_off;
        return vec4<f32>(
            f32(in_a[off]),
            f32(in_a[off + 1u]),
            f32(in_a[off + 2u]),
            f32(in_a[off + 3u]),
        );
    }
    return vec4<f32>(0.0);
}

//!if NIBBLES_PER_WORD == 4
/// Dequantizes 4 consecutive 8-bit unsigned codes packed in `packed`.
fn gemm_dequant_byte4(packed: u32, s: f32, b: f32) -> vec4<f32> {
    return vec4<f32>(
        fma(s, f32(packed & 0xFFu), b),
        fma(s, f32((packed >> 8u) & 0xFFu), b),
        fma(s, f32((packed >> 16u) & 0xFFu), b),
        fma(s, f32((packed >> 24u) & 0xFFu), b),
    );
}
//!else
/// Dequantizes 4 consecutive 4-bit nibbles starting at bit offset `bit_base` in `packed`.
fn gemm_dequant_nib4(packed: u32, bit_base: u32, s: f32, b: f32) -> vec4<f32> {
    return vec4<f32>(
        s * f32((packed >> bit_base) & 0xFu) + b,
        s * f32((packed >> (bit_base + 4u)) & 0xFu) + b,
        s * f32((packed >> (bit_base + 8u)) & 0xFu) + b,
        s * f32((packed >> (bit_base + 12u)) & 0xFu) + b,
    );
}
//!endif

/// Stages a `[RB_K, 64]` transposed slice of `W` into `rb_w64`.
fn gemm_stage_w64_slice(tid: u32, col0: u32, k0: u32, cols_n: u32) {
    let words_per_row = params.k / NIBBLES_PER_WORD;
    let groups_per_row = params.k / QUANT_GROUP_SIZE;
//!if NIBBLES_PER_WORD == 4
    let w_row_sub = tid >> 3u;
    let w_col_word = tid & 7u;
    let w_k_base = w_col_word * 4u;
    let k_word_off = (k0 >> 2u) + w_col_word;
    let k_group = (k0 + w_k_base) / QUANT_GROUP_SIZE;

    for (var wpass = 0u; wpass < RB_W64_N; wpass = wpass + 16u) {
        let wr = w_row_sub + wpass;
        let gn = col0 + wr;
        var b4 = vec4<f32>(0.0);
        if (gn < cols_n) {
            let sb = gemm_load_sb(gn * groups_per_row + k_group);
            let packed = w_q[gn * words_per_row + k_word_off];
            b4 = gemm_dequant_byte4(packed, sb.x, sb.y);
        }
        rb_w64[w_k_base * RB_W64_STRIDE + wr] = b4.x;
        rb_w64[(w_k_base + 1u) * RB_W64_STRIDE + wr] = b4.y;
        rb_w64[(w_k_base + 2u) * RB_W64_STRIDE + wr] = b4.z;
        rb_w64[(w_k_base + 3u) * RB_W64_STRIDE + wr] = b4.w;
    }
//!else
    let w_row_sub = tid >> 2u;
    let w_col_word = tid & 3u;
    let w_k_base = w_col_word * 8u;
    let k_word_off = (k0 >> 3u) + w_col_word;
    let k_group = k0 / QUANT_GROUP_SIZE;

    for (var wpass = 0u; wpass < RB_W64_N; wpass = wpass + 32u) {
        let wr = w_row_sub + wpass;
        let gn = col0 + wr;
        var lo = vec4<f32>(0.0);
        var hi = vec4<f32>(0.0);
        if (gn < cols_n) {
            let sb = gemm_load_sb(gn * groups_per_row + k_group);
            let packed = w_q[gn * words_per_row + k_word_off];
            lo = gemm_dequant_nib4(packed, 0u, sb.x, sb.y);
            hi = gemm_dequant_nib4(packed, 16u, sb.x, sb.y);
        }
        rb_w64[w_k_base * RB_W64_STRIDE + wr] = lo.x;
        rb_w64[(w_k_base + 1u) * RB_W64_STRIDE + wr] = lo.y;
        rb_w64[(w_k_base + 2u) * RB_W64_STRIDE + wr] = lo.z;
        rb_w64[(w_k_base + 3u) * RB_W64_STRIDE + wr] = lo.w;
        rb_w64[(w_k_base + 4u) * RB_W64_STRIDE + wr] = hi.x;
        rb_w64[(w_k_base + 5u) * RB_W64_STRIDE + wr] = hi.y;
        rb_w64[(w_k_base + 6u) * RB_W64_STRIDE + wr] = hi.z;
        rb_w64[(w_k_base + 7u) * RB_W64_STRIDE + wr] = hi.w;
    }
//!endif
}

/// Stages a `[RB_K, 32]` transposed slice of `W` into `rb_w32`.
fn gemm_stage_w32_slice(tid: u32, col0: u32, k0: u32, cols_n: u32) {
    let words_per_row = params.k / NIBBLES_PER_WORD;
    let groups_per_row = params.k / QUANT_GROUP_SIZE;
//!if NIBBLES_PER_WORD == 4
    let w_row_sub = tid >> 3u;
    let w_col_word = tid & 7u;
    let w_k_base = w_col_word * 4u;
    let k_word_off = (k0 >> 2u) + w_col_word;
    let k_group = (k0 + w_k_base) / QUANT_GROUP_SIZE;

    for (var wpass = 0u; wpass < RB_W32_N; wpass = wpass + 16u) {
        let wr = w_row_sub + wpass;
        let gn = col0 + wr;
        var b4 = vec4<f32>(0.0);
        if (gn < cols_n) {
            let sb = gemm_load_sb(gn * groups_per_row + k_group);
            let packed = w_q[gn * words_per_row + k_word_off];
            b4 = gemm_dequant_byte4(packed, sb.x, sb.y);
        }
        rb_w32[w_k_base * RB_W32_STRIDE + wr] = b4.x;
        rb_w32[(w_k_base + 1u) * RB_W32_STRIDE + wr] = b4.y;
        rb_w32[(w_k_base + 2u) * RB_W32_STRIDE + wr] = b4.z;
        rb_w32[(w_k_base + 3u) * RB_W32_STRIDE + wr] = b4.w;
    }
//!else
    let w_row_sub = tid >> 2u;
    let w_col_word = tid & 3u;
    let w_k_base = w_col_word * 8u;
    let k_word_off = (k0 >> 3u) + w_col_word;
    let k_group = k0 / QUANT_GROUP_SIZE;
    let gn = col0 + w_row_sub;

    var lo = vec4<f32>(0.0);
    var hi = vec4<f32>(0.0);
    if (gn < cols_n) {
        let sb = gemm_load_sb(gn * groups_per_row + k_group);
        let packed = w_q[gn * words_per_row + k_word_off];
        lo = gemm_dequant_nib4(packed, 0u, sb.x, sb.y);
        hi = gemm_dequant_nib4(packed, 16u, sb.x, sb.y);
    }
    rb_w32[w_k_base * RB_W32_STRIDE + w_row_sub] = lo.x;
    rb_w32[(w_k_base + 1u) * RB_W32_STRIDE + w_row_sub] = lo.y;
    rb_w32[(w_k_base + 2u) * RB_W32_STRIDE + w_row_sub] = lo.z;
    rb_w32[(w_k_base + 3u) * RB_W32_STRIDE + w_row_sub] = lo.w;
    rb_w32[(w_k_base + 4u) * RB_W32_STRIDE + w_row_sub] = hi.x;
    rb_w32[(w_k_base + 5u) * RB_W32_STRIDE + w_row_sub] = hi.y;
    rb_w32[(w_k_base + 6u) * RB_W32_STRIDE + w_row_sub] = hi.z;
    rb_w32[(w_k_base + 7u) * RB_W32_STRIDE + w_row_sub] = hi.w;
//!endif
}

fn gemm_read_w64_vec4(kk: u32, tx: u32) -> vec4<f32> {
    let base = kk * RB_W64_STRIDE + tx * RB_COLS_PER_THREAD;
    return vec4<f32>(rb_w64[base], rb_w64[base + 1u], rb_w64[base + 2u], rb_w64[base + 3u]);
}

fn gemm_read_w32_vec4(kk: u32, tx: u32) -> vec4<f32> {
    let base = kk * RB_W32_STRIDE + tx * RB_COLS_PER_THREAD;
    return vec4<f32>(rb_w32[base], rb_w32[base + 1u], rb_w32[base + 2u], rb_w32[base + 3u]);
}

/// Store 4 contiguous output columns of `row` (replacing or accumulating per `GEMM_ACCUMULATE_FLAG`).
fn store_gemm_row4(row: u32, col_base: u32, vals: vec4<f32>) {
    if (row < params.m) {
        let cols_n = params.n & GEMM_N_COLS_MASK;
        let accumulate = (params.n & GEMM_ACCUMULATE_FLAG) != 0u;
        let row_off = row * cols_n;
        if (col_base + 3u < cols_n) {
            if (accumulate) {
                out_c[row_off + col_base] = Scalar(f32(out_c[row_off + col_base]) + vals.x);
                out_c[row_off + col_base + 1u] = Scalar(f32(out_c[row_off + col_base + 1u]) + vals.y);
                out_c[row_off + col_base + 2u] = Scalar(f32(out_c[row_off + col_base + 2u]) + vals.z);
                out_c[row_off + col_base + 3u] = Scalar(f32(out_c[row_off + col_base + 3u]) + vals.w);
            } else {
                out_c[row_off + col_base] = Scalar(vals.x);
                out_c[row_off + col_base + 1u] = Scalar(vals.y);
                out_c[row_off + col_base + 2u] = Scalar(vals.z);
                out_c[row_off + col_base + 3u] = Scalar(vals.w);
            }
        } else {
            if (col_base < cols_n) {
                out_c[row_off + col_base] =
                    Scalar(select(vals.x, f32(out_c[row_off + col_base]) + vals.x, accumulate));
            }
            if (col_base + 1u < cols_n) {
                out_c[row_off + col_base + 1u] =
                    Scalar(select(vals.y, f32(out_c[row_off + col_base + 1u]) + vals.y, accumulate));
            }
            if (col_base + 2u < cols_n) {
                out_c[row_off + col_base + 2u] =
                    Scalar(select(vals.z, f32(out_c[row_off + col_base + 2u]) + vals.z, accumulate));
            }
        }
    }
}

/// Stores the first `row_count` (`2`, `3`, or `4`) rows of a thread's `GemmTileAcc` block.
fn store_gemm_tile_acc(row_base: u32, col_base: u32, row_count: u32, acc: GemmTileAcc) {
    store_gemm_row4(row_base, col_base, acc.r0);
    store_gemm_row4(row_base + 1u, col_base, acc.r1);
    if (row_count >= 3u) {
        store_gemm_row4(row_base + 2u, col_base, acc.r2);
    }
    if (row_count >= 4u) {
        store_gemm_row4(row_base + 3u, col_base, acc.r3);
    }
}

/// Executes one `(row0, col0)` tile of size `(32, 64)` (`4x4` per thread).
fn gemm_exec_tile_m32x64(tid: u32, row0: u32, col0: u32) {
    let tx = tid & 15u;
    let ty = tid >> 4u;
    let cols_n = params.n & GEMM_N_COLS_MASK;
    let a_row_sub = tid >> 3u;
    let a_k = (tid & 7u) * 4u;
    var acc = gemm_zero_acc();

    for (var k0 = 0u; k0 < params.k; k0 = k0 + RB_K) {
        for (var apass = 0u; apass < RB_M32; apass = apass + 16u) {
            let ar = a_row_sub + apass;
            let a4 = gemm_read_a4(row0 + ar, k0 + a_k);
            rb_a32[a_k * RB_A32_STRIDE + ar] = a4.x;
            rb_a32[(a_k + 1u) * RB_A32_STRIDE + ar] = a4.y;
            rb_a32[(a_k + 2u) * RB_A32_STRIDE + ar] = a4.z;
            rb_a32[(a_k + 3u) * RB_A32_STRIDE + ar] = a4.w;
        }
        gemm_stage_w64_slice(tid, col0, k0, cols_n);
        workgroupBarrier();

        for (var kk = 0u; kk < RB_K; kk = kk + 1u) {
            let a_base = kk * RB_A32_STRIDE + ty * 4u;
            let b = gemm_read_w64_vec4(kk, tx);
            acc.r0 = fma(vec4<f32>(rb_a32[a_base]), b, acc.r0);
            acc.r1 = fma(vec4<f32>(rb_a32[a_base + 1u]), b, acc.r1);
            acc.r2 = fma(vec4<f32>(rb_a32[a_base + 2u]), b, acc.r2);
            acc.r3 = fma(vec4<f32>(rb_a32[a_base + 3u]), b, acc.r3);
        }
        if (k0 + RB_K < params.k) {
            workgroupBarrier();
        }
    }
    store_gemm_tile_acc(row0 + ty * 4u, col0 + tx * RB_COLS_PER_THREAD, 4u, acc);
}

/// Executes one `(row0, col0)` tile of size `(16, 64)` (`2x4` per thread).
fn gemm_exec_tile_m16x64(tid: u32, row0: u32, col0: u32) {
    let tx = tid & 15u;
    let ty = tid >> 4u;
    let cols_n = params.n & GEMM_N_COLS_MASK;
    let a_row = tid >> 3u;
    let a_k = (tid & 7u) * 4u;
    var acc = gemm_zero_acc();

    for (var k0 = 0u; k0 < params.k; k0 = k0 + RB_K) {
        let a4 = gemm_read_a4(row0 + a_row, k0 + a_k);
        rb_a16[a_k * RB_A16_STRIDE + a_row] = a4.x;
        rb_a16[(a_k + 1u) * RB_A16_STRIDE + a_row] = a4.y;
        rb_a16[(a_k + 2u) * RB_A16_STRIDE + a_row] = a4.z;
        rb_a16[(a_k + 3u) * RB_A16_STRIDE + a_row] = a4.w;
        gemm_stage_w64_slice(tid, col0, k0, cols_n);
        workgroupBarrier();

        for (var kk = 0u; kk < RB_K; kk = kk + 1u) {
            let a_base = kk * RB_A16_STRIDE + ty * 2u;
            let b = gemm_read_w64_vec4(kk, tx);
            acc.r0 = fma(vec4<f32>(rb_a16[a_base]), b, acc.r0);
            acc.r1 = fma(vec4<f32>(rb_a16[a_base + 1u]), b, acc.r1);
        }
        if (k0 + RB_K < params.k) {
            workgroupBarrier();
        }
    }
    store_gemm_tile_acc(row0 + ty * 2u, col0 + tx * RB_COLS_PER_THREAD, 2u, acc);
}

/// Executes one `(row0, col0)` tile of size `(24, 64)` (`3x4` per thread).
fn gemm_exec_tile_m24x64(tid: u32, row0: u32, col0: u32) {
    let tx = tid & 15u;
    let ty = tid >> 4u;
    let cols_n = params.n & GEMM_N_COLS_MASK;
    let a_row_sub = tid >> 3u;
    let a_k = (tid & 7u) * 4u;
    var acc = gemm_zero_acc();

    for (var k0 = 0u; k0 < params.k; k0 = k0 + RB_K) {
        for (var apass = 0u; apass < RB_M24; apass = apass + 16u) {
            let ar = a_row_sub + apass;
            if (ar < RB_M24) {
                let a4 = gemm_read_a4(row0 + ar, k0 + a_k);
                rb_a24[a_k * RB_A24_STRIDE + ar] = a4.x;
                rb_a24[(a_k + 1u) * RB_A24_STRIDE + ar] = a4.y;
                rb_a24[(a_k + 2u) * RB_A24_STRIDE + ar] = a4.z;
                rb_a24[(a_k + 3u) * RB_A24_STRIDE + ar] = a4.w;
            }
        }
        gemm_stage_w64_slice(tid, col0, k0, cols_n);
        workgroupBarrier();

        for (var kk = 0u; kk < RB_K; kk = kk + 1u) {
            let a_base = kk * RB_A24_STRIDE + ty * 3u;
            let b = gemm_read_w64_vec4(kk, tx);
            acc.r0 = fma(vec4<f32>(rb_a24[a_base]), b, acc.r0);
            acc.r1 = fma(vec4<f32>(rb_a24[a_base + 1u]), b, acc.r1);
            acc.r2 = fma(vec4<f32>(rb_a24[a_base + 2u]), b, acc.r2);
        }
        if (k0 + RB_K < params.k) {
            workgroupBarrier();
        }
    }
    store_gemm_tile_acc(row0 + ty * 3u, col0 + tx * RB_COLS_PER_THREAD, 3u, acc);
}

/// Executes one `(row0, col0)` tile of size `(48, 32)` (`3x4` per thread).
fn gemm_exec_tile_m48x32(tid: u32, row0: u32, col0: u32) {
    let tx = tid & 7u;
    let ty = tid >> 3u;
    let cols_n = params.n & GEMM_N_COLS_MASK;
    let a_row_sub = tid >> 3u;
    let a_k = (tid & 7u) * 4u;
    var acc = gemm_zero_acc();

    for (var k0 = 0u; k0 < params.k; k0 = k0 + RB_K) {
        for (var apass = 0u; apass < RB_M48; apass = apass + 16u) {
            let ar = a_row_sub + apass;
            let a4 = gemm_read_a4(row0 + ar, k0 + a_k);
            rb_a48[a_k * RB_A48_STRIDE + ar] = a4.x;
            rb_a48[(a_k + 1u) * RB_A48_STRIDE + ar] = a4.y;
            rb_a48[(a_k + 2u) * RB_A48_STRIDE + ar] = a4.z;
            rb_a48[(a_k + 3u) * RB_A48_STRIDE + ar] = a4.w;
        }
        gemm_stage_w32_slice(tid, col0, k0, cols_n);
        workgroupBarrier();

        for (var kk = 0u; kk < RB_K; kk = kk + 1u) {
            let a_base = kk * RB_A48_STRIDE + ty * 3u;
            let b = gemm_read_w32_vec4(kk, tx);
            acc.r0 = fma(vec4<f32>(rb_a48[a_base]), b, acc.r0);
            acc.r1 = fma(vec4<f32>(rb_a48[a_base + 1u]), b, acc.r1);
            acc.r2 = fma(vec4<f32>(rb_a48[a_base + 2u]), b, acc.r2);
        }
        if (k0 + RB_K < params.k) {
            workgroupBarrier();
        }
    }
    store_gemm_tile_acc(row0 + ty * 3u, col0 + tx * RB_COLS_PER_THREAD, 3u, acc);
}
