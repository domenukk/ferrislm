/*! ---
name: kquant_block
description: "Single template-parameterised decoder for the 256-weight K-quant / I-quant super-block family (Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, IQ4_XS). The (SUB_BITS, HIGH_BITS, SCALE_BITS, HAS_MIN, LUT) tuple selects the GGUF byte layout; everything past the two per-format address/scale helpers is one shared body that both the f32 MMV loop (qgemv_core) and the Q8_1 integer MMQ staging loop (mmq) consume 8 weights at a time. Contract: the including module MUST declare `fn load_w_q_word(word_idx: u32) -> u32` over the little-endian u32 view of the raw block bytes and MUST include kquant_common.tmpl.wgsl (K_IQ4_NL, unpack_q4_k_scale_min) (L148.A.1)."
params:
  - SUB_BITS = u32
  - HIGH_BITS = u32
  - SCALE_BITS = u32
  - HAS_MIN = bool
  - LUT = bool
--- */

/// Weights decoded per shared-body step (matches `Act8` / one `i8x4` word pair).
const KQ_CHUNK_ELEMS: u32 = 8u;
/// Weights per `Q8_1` activation block.
const KQ_Q8_BLOCK_ELEMS: u32 = 32u;
/// Low-bit code mask (`(1 << SUB_BITS) - 1`).
const KQ_LO_MASK: u32 = (1u << SUB_BITS) - 1u;
/// High-bit code mask (`(1 << HIGH_BITS) - 1`).
const KQ_HI_MASK: u32 = (1u << HIGH_BITS) - 1u;
/// Signed-code zero offset (`1 << (SUB_BITS + HIGH_BITS - 1)`, e.g. `32` for Q6_K, `4` for Q3_K, `8` for Q4_0).
const KQ_SIGNED_OFFSET: i32 = i32(1u << (SUB_BITS + HIGH_BITS - 1u));

//!if SUB_BITS == 4 && HIGH_BITS == 2 && SCALE_BITS == 8 && !HAS_MIN && !LUT
// Q6_K: ql[128] @0, qh[64] @128, i8 scales[16] @192, f16 d @208 (210 B, 16 sub-blocks of 16).
const KQ_SUPER_BLOCK_ELEMS: u32 = 256u;
const KQ_BYTES_PER_BLOCK: u32 = 210u;
const KQ_SUB_ELEMS: u32 = 16u;
const KQ_QL_OFF: u32 = 0u;
const KQ_QH_OFF: u32 = 128u;
const KQ_SCALES_OFF: u32 = 192u;
const KQ_D_OFF: u32 = 208u;
//!elif SUB_BITS == 4 && HIGH_BITS == 1 && SCALE_BITS == 6 && HAS_MIN && !LUT
// Q5_K: f16 d @0, f16 dmin @2, scales[12] @4, qh[32] @16, qs[128] @48 (176 B, 8 sub-blocks of 32).
const KQ_SUPER_BLOCK_ELEMS: u32 = 256u;
const KQ_BYTES_PER_BLOCK: u32 = 176u;
const KQ_SUB_ELEMS: u32 = 32u;
const KQ_D_OFF: u32 = 0u;
const KQ_DMIN_OFF: u32 = 2u;
const KQ_SCALES_OFF: u32 = 4u;
const KQ_QH_OFF: u32 = 16u;
const KQ_QL_OFF: u32 = 48u;
//!elif SUB_BITS == 4 && HIGH_BITS == 0 && SCALE_BITS == 6 && HAS_MIN && !LUT
// Q4_K: f16 d @0, f16 dmin @2, scales[12] @4, qs[128] @16 (144 B, 8 sub-blocks of 32).
const KQ_SUPER_BLOCK_ELEMS: u32 = 256u;
const KQ_BYTES_PER_BLOCK: u32 = 144u;
const KQ_SUB_ELEMS: u32 = 32u;
const KQ_D_OFF: u32 = 0u;
const KQ_DMIN_OFF: u32 = 2u;
const KQ_SCALES_OFF: u32 = 4u;
const KQ_QL_OFF: u32 = 16u;
//!elif SUB_BITS == 2 && HIGH_BITS == 1 && SCALE_BITS == 6 && !HAS_MIN && !LUT
// Q3_K: hmask[32] @0, qs[64] @32, scales[12] @96, f16 d @108 (110 B, 16 sub-blocks of 16).
const KQ_SUPER_BLOCK_ELEMS: u32 = 256u;
const KQ_BYTES_PER_BLOCK: u32 = 110u;
const KQ_SUB_ELEMS: u32 = 16u;
const KQ_QH_OFF: u32 = 0u;
const KQ_QL_OFF: u32 = 32u;
const KQ_SCALES_OFF: u32 = 96u;
const KQ_D_OFF: u32 = 108u;
//!elif SUB_BITS == 2 && HIGH_BITS == 0 && SCALE_BITS == 4 && HAS_MIN && !LUT
// Q2_K: scales[16] @0, qs[64] @16, f16 d @80, f16 dmin @82 (84 B, 16 sub-blocks of 16).
const KQ_SUPER_BLOCK_ELEMS: u32 = 256u;
const KQ_BYTES_PER_BLOCK: u32 = 84u;
const KQ_SUB_ELEMS: u32 = 16u;
const KQ_SCALES_OFF: u32 = 0u;
const KQ_QL_OFF: u32 = 16u;
const KQ_D_OFF: u32 = 80u;
const KQ_DMIN_OFF: u32 = 82u;
//!elif SUB_BITS == 4 && HIGH_BITS == 0 && SCALE_BITS == 6 && !HAS_MIN && LUT
// IQ4_XS: f16 d @0, u16 scales_h @2, scales_l[4] @4, qs[128] @8 (136 B, 8 sub-blocks of 32).
const KQ_SUPER_BLOCK_ELEMS: u32 = 256u;
const KQ_BYTES_PER_BLOCK: u32 = 136u;
const KQ_SUB_ELEMS: u32 = 32u;
const KQ_D_OFF: u32 = 0u;
const KQ_SCALES_H_OFF: u32 = 2u;
const KQ_SCALES_L_OFF: u32 = 4u;
const KQ_QL_OFF: u32 = 8u;
//!elif SUB_BITS == 4 && HIGH_BITS == 0 && SCALE_BITS == 0 && !HAS_MIN && !LUT
// Q4_0: f16 d @0, qs[16] @2 (18 B, 1 block of 32).
const KQ_SUPER_BLOCK_ELEMS: u32 = 32u;
const KQ_BYTES_PER_BLOCK: u32 = 18u;
const KQ_SUB_ELEMS: u32 = 32u;
const KQ_D_OFF: u32 = 0u;
const KQ_QL_OFF: u32 = 2u;
//!elif SUB_BITS == 4 && HIGH_BITS == 0 && SCALE_BITS == 0 && !HAS_MIN && LUT
// IQ4_NL: f16 d @0, qs[16] @2 (18 B, 1 block of 32).
const KQ_SUPER_BLOCK_ELEMS: u32 = 32u;
const KQ_BYTES_PER_BLOCK: u32 = 18u;
const KQ_SUB_ELEMS: u32 = 32u;
const KQ_D_OFF: u32 = 0u;
const KQ_QL_OFF: u32 = 2u;
//!elif SUB_BITS == 8 && HIGH_BITS == 0 && SCALE_BITS == 0 && !HAS_MIN && !LUT
// Q8_0: f16 d @0, i8 qs[32] @2 (34 B, 1 block of 32).
const KQ_SUPER_BLOCK_ELEMS: u32 = 32u;
const KQ_BYTES_PER_BLOCK: u32 = 34u;
const KQ_SUB_ELEMS: u32 = 32u;
const KQ_D_OFF: u32 = 0u;
const KQ_QL_OFF: u32 = 2u;
//!else
//!panic "kquant_block: unsupported (SUB_BITS={{SUB_BITS}}, HIGH_BITS={{HIGH_BITS}}, SCALE_BITS={{SCALE_BITS}}, HAS_MIN={{HAS_MIN}}, LUT={{LUT}}) layout"
//!endif

/// Sub-blocks per super-block (`8` or `16`).
const KQ_SUBBLOCKS: u32 = KQ_SUPER_BLOCK_ELEMS / KQ_SUB_ELEMS;
/// 8-weight chunks per sub-block (`2` or `4`).
const KQ_CHUNKS_PER_SUB: u32 = KQ_SUB_ELEMS / KQ_CHUNK_ELEMS;
/// Sub-blocks covered by one 32-weight `Q8_1` activation block (`1` or `2`).
const KQ_SUBS_PER_Q8_BLOCK: u32 = KQ_Q8_BLOCK_ELEMS / KQ_SUB_ELEMS;
//!if HAS_MIN
/// Compile-time flag indicating whether the layout carries a per-sub-block `min` offset.
const KQ_HAS_MIN: bool = true;
//!else
/// Compile-time flag indicating whether the layout carries a per-sub-block `min` offset.
const KQ_HAS_MIN: bool = false;
//!endif

/// Loads the little-endian `u32` at block byte offset `byte_off`; K-quant blocks are only 2-byte
/// aligned (Q6_K = 210 B, Q3_K = 110 B), so a half-word-offset load is stitched from two words.
fn kq_load_u32(byte_off: u32) -> u32 {
    let word = byte_off >> 2u;
    let lo = load_w_q_word(word);
    if ((byte_off & 2u) == 0u) {
        return lo;
    }
    let hi = load_w_q_word(word + 1u);
    return (lo >> 16u) | (hi << 16u);
}

/// Loads two consecutive little-endian `u32` words starting at even block byte offset `byte_off`,
/// reading only 3 aligned words (instead of 4) whenever `byte_off % 4 == 2`.
fn kq_load_u32x2(byte_off: u32) -> vec2<u32> {
    let word = byte_off >> 2u;
    let w0 = load_w_q_word(word);
    let w1 = load_w_q_word(word + 1u);
    if ((byte_off & 2u) == 0u) {
        return vec2<u32>(w0, w1);
    }
    let w2 = load_w_q_word(word + 2u);
    return vec2<u32>((w0 >> 16u) | (w1 << 16u), (w1 >> 16u) | (w2 << 16u));
}

/// Loads the `u16` at (even) block byte offset `byte_off` into the low 16 bits.
fn kq_load_u16(byte_off: u32) -> u32 {
    let word = load_w_q_word(byte_off >> 2u);
    return select(word & 0xFFFFu, word >> 16u, (byte_off & 2u) != 0u);
}

/// Loads the byte at block byte offset `byte_off`.
fn kq_load_u8(byte_off: u32) -> u32 {
    return (load_w_q_word(byte_off >> 2u) >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

/// Decodes IEEE `f16` bits held in the low 16 bits of `bits` (including exact subnormals via `flm_f16_to_f32`).
fn kq_f16(bits: u32) -> f32 {
    return flm_f16_to_f32(bits & 0xFFFFu);
}

/// Byte addresses (block-relative) and in-byte shifts of the 8 low-bit and 8 high-bit codes of
/// chunk `c` (`0..KQ_CHUNKS_PER_SUB`) of sub-block `j` (`0..KQ_SUBBLOCKS`).
struct KqChunkAddr {
    lo_byte: u32,
    lo_shift: u32,
    hi_byte: u32,
    hi_shift: u32,
}

/// Effective `(scale, min)` of sub-block `j`: `w = scale * code - min` (`min == 0` without HAS_MIN).
struct KqScaleMin {
    scale: f32,
    min: f32,
}

//!if SUB_BITS == 4 && HIGH_BITS == 2 && SCALE_BITS == 8 && !HAS_MIN && !LUT
fn kq_chunk_addr(j: u32, c: u32) -> KqChunkAddr {
    let i0 = j * KQ_SUB_ELEMS + c * KQ_CHUNK_ELEMS;
    let half = i0 >> 7u;
    let r = i0 & 127u;
    let n = r >> 5u;
    let t = r & 31u;
    return KqChunkAddr(
        KQ_QL_OFF + half * 64u + t + 32u * (n & 1u),
        4u * (n >> 1u),
        KQ_QH_OFF + half * 32u + t,
        2u * n,
    );
}

fn kq_scale_min(sb_byte: u32, j: u32) -> KqScaleMin {
    let d = kq_f16(kq_load_u16(sb_byte + KQ_D_OFF));
    let sc_byte = kq_load_u8(sb_byte + KQ_SCALES_OFF + j);
    let sc = extractBits(bitcast<i32>(sc_byte), 0u, 8u);
    return KqScaleMin(d * f32(sc), 0.0);
}
//!elif SUB_BITS == 4 && HIGH_BITS == 1 && SCALE_BITS == 6 && HAS_MIN && !LUT
fn kq_chunk_addr(j: u32, c: u32) -> KqChunkAddr {
    let k0 = c * KQ_CHUNK_ELEMS;
    return KqChunkAddr(
        KQ_QL_OFF + (j >> 1u) * 32u + k0,
        4u * (j & 1u),
        KQ_QH_OFF + k0,
        j,
    );
}

fn kq_scale_min(sb_byte: u32, j: u32) -> KqScaleMin {
    let d = kq_f16(kq_load_u16(sb_byte + KQ_D_OFF));
    let dmin = kq_f16(kq_load_u16(sb_byte + KQ_DMIN_OFF));
    let w0 = kq_load_u32(sb_byte + KQ_SCALES_OFF);
    let w1 = kq_load_u32(sb_byte + KQ_SCALES_OFF + 4u);
    let w2 = kq_load_u32(sb_byte + KQ_SCALES_OFF + 8u);
    let sc_m = unpack_q4_k_scale_min(j, w0, w1, w2);
    return KqScaleMin(d * f32(sc_m.x), dmin * f32(sc_m.y));
}
//!elif SUB_BITS == 4 && HIGH_BITS == 0 && SCALE_BITS == 6 && HAS_MIN && !LUT
fn kq_chunk_addr(j: u32, c: u32) -> KqChunkAddr {
    return KqChunkAddr(
        KQ_QL_OFF + (j >> 1u) * 32u + c * KQ_CHUNK_ELEMS,
        4u * (j & 1u),
        0u,
        0u,
    );
}

fn kq_scale_min(sb_byte: u32, j: u32) -> KqScaleMin {
    let d = kq_f16(kq_load_u16(sb_byte + KQ_D_OFF));
    let dmin = kq_f16(kq_load_u16(sb_byte + KQ_DMIN_OFF));
    let w0 = kq_load_u32(sb_byte + KQ_SCALES_OFF);
    let w1 = kq_load_u32(sb_byte + KQ_SCALES_OFF + 4u);
    let w2 = kq_load_u32(sb_byte + KQ_SCALES_OFF + 8u);
    let sc_m = unpack_q4_k_scale_min(j, w0, w1, w2);
    return KqScaleMin(d * f32(sc_m.x), dmin * f32(sc_m.y));
}
//!elif SUB_BITS == 2 && HIGH_BITS == 1 && SCALE_BITS == 6 && !HAS_MIN && !LUT
fn kq_chunk_addr(j: u32, c: u32) -> KqChunkAddr {
    let half = j >> 3u;
    let s_idx = (j >> 1u) & 3u;
    let sub_half = j & 1u;
    let byte_in_half = sub_half * 16u + c * KQ_CHUNK_ELEMS;
    return KqChunkAddr(
        KQ_QL_OFF + half * 32u + byte_in_half,
        2u * s_idx,
        KQ_QH_OFF + byte_in_half,
        half * 4u + s_idx,
    );
}

fn kq_scale_min(sb_byte: u32, j: u32) -> KqScaleMin {
    let d = kq_f16(kq_load_u16(sb_byte + KQ_D_OFF));
    let jj = j & 3u;
    let q = j >> 2u;
    let lo_byte = kq_load_u8(sb_byte + KQ_SCALES_OFF + jj + 4u * (q & 1u));
    let hi_byte = kq_load_u8(sb_byte + KQ_SCALES_OFF + 8u + jj);
    let low4 = (lo_byte >> (4u * (q >> 1u))) & 0xFu;
    let high2 = (hi_byte >> (2u * q)) & 3u;
    let sc = i32(low4 | (high2 << 4u)) - 32;
    return KqScaleMin(d * f32(sc), 0.0);
}
//!elif SUB_BITS == 2 && HIGH_BITS == 0 && SCALE_BITS == 4 && HAS_MIN && !LUT
fn kq_chunk_addr(j: u32, c: u32) -> KqChunkAddr {
    let half = j >> 3u;
    let s_idx = (j >> 1u) & 3u;
    let sub_half = j & 1u;
    return KqChunkAddr(
        KQ_QL_OFF + half * 32u + sub_half * 16u + c * KQ_CHUNK_ELEMS,
        2u * s_idx,
        0u,
        0u,
    );
}

fn kq_scale_min(sb_byte: u32, j: u32) -> KqScaleMin {
    let d = kq_f16(kq_load_u16(sb_byte + KQ_D_OFF));
    let dmin = kq_f16(kq_load_u16(sb_byte + KQ_DMIN_OFF));
    let sc_byte = kq_load_u8(sb_byte + KQ_SCALES_OFF + j);
    return KqScaleMin(d * f32(sc_byte & 0xFu), dmin * f32(sc_byte >> 4u));
}
//!elif SUB_BITS == 4 && HIGH_BITS == 0 && SCALE_BITS == 6 && !HAS_MIN && LUT
fn kq_chunk_addr(j: u32, c: u32) -> KqChunkAddr {
    return KqChunkAddr(
        KQ_QL_OFF + j * 16u + (c & 1u) * KQ_CHUNK_ELEMS,
        4u * (c >> 1u),
        0u,
        0u,
    );
}

fn kq_scale_min(sb_byte: u32, j: u32) -> KqScaleMin {
    let d = kq_f16(kq_load_u16(sb_byte + KQ_D_OFF));
    let scales_h = kq_load_u16(sb_byte + KQ_SCALES_H_OFF);
    let sl_byte = kq_load_u8(sb_byte + KQ_SCALES_L_OFF + (j >> 1u));
    let low4 = (sl_byte >> ((j & 1u) * 4u)) & 0xFu;
    let high2 = (scales_h >> (2u * j)) & 3u;
    let sc = i32(low4 | (high2 << 4u)) - 32;
    return KqScaleMin(d * f32(sc), 0.0);
}
//!elif SUB_BITS == 4 && HIGH_BITS == 0 && SCALE_BITS == 0 && !HAS_MIN
fn kq_chunk_addr(_j: u32, c: u32) -> KqChunkAddr {
    return KqChunkAddr(
        KQ_QL_OFF + (c & 1u) * KQ_CHUNK_ELEMS,
        4u * (c >> 1u),
        0u,
        0u,
    );
}

fn kq_scale_min(sb_byte: u32, _j: u32) -> KqScaleMin {
    return KqScaleMin(kq_f16(kq_load_u16(sb_byte + KQ_D_OFF)), 0.0);
}
//!elif SUB_BITS == 8 && HIGH_BITS == 0 && SCALE_BITS == 0 && !HAS_MIN && !LUT
fn kq_chunk_addr(_j: u32, c: u32) -> KqChunkAddr {
    return KqChunkAddr(
        KQ_QL_OFF + c * KQ_CHUNK_ELEMS,
        0u,
        0u,
        0u,
    );
}

fn kq_scale_min(sb_byte: u32, _j: u32) -> KqScaleMin {
    return KqScaleMin(kq_f16(kq_load_u16(sb_byte + KQ_D_OFF)), 0.0);
}
//!endif

/// Eight consecutive raw codes of one chunk, `lo[b]` = weights `0..3`, `hi[b]` = weights `4..7`.
struct KqCodes8 {
    lo: vec4<u32>,
    hi: vec4<u32>,
}

/// Extracts the 4 codes held in byte lanes of `lo_word` / `hi_word` at in-byte shifts `lo_shift` / `hi_shift`.
fn kq_codes4(lo_word: u32, lo_shift: u32, hi_word: u32, hi_shift: u32) -> vec4<u32> {
    let lw = lo_word >> lo_shift;
    var c0 = lw & KQ_LO_MASK;
    var c1 = (lw >> 8u) & KQ_LO_MASK;
    var c2 = (lw >> 16u) & KQ_LO_MASK;
    var c3 = (lw >> 24u) & KQ_LO_MASK;
//!if HIGH_BITS != 0
    let hw = hi_word >> hi_shift;
    c0 = c0 | ((hw & KQ_HI_MASK) << SUB_BITS);
    c1 = c1 | (((hw >> 8u) & KQ_HI_MASK) << SUB_BITS);
    c2 = c2 | (((hw >> 16u) & KQ_HI_MASK) << SUB_BITS);
    c3 = c3 | (((hw >> 24u) & KQ_HI_MASK) << SUB_BITS);
//!endif
    return vec4<u32>(c0, c1, c2, c3);
}

/// Raw unsigned codes of chunk `c` of sub-block `j` in the super-block at byte offset `sb_byte`.
fn kq_chunk_codes(sb_byte: u32, j: u32, c: u32) -> KqCodes8 {
    let addr = kq_chunk_addr(j, c);
    let lo = kq_load_u32x2(sb_byte + addr.lo_byte);
    var hi = vec2<u32>(0u, 0u);
//!if HIGH_BITS != 0
    hi = kq_load_u32x2(sb_byte + addr.hi_byte);
//!endif
    return KqCodes8(
        kq_codes4(lo.x, addr.lo_shift, hi.x, addr.hi_shift),
        kq_codes4(lo.y, addr.lo_shift, hi.y, addr.hi_shift),
    );
}

/// Integer weight value of a raw code before the sub-block scale: the code itself for affine
/// (HAS_MIN) layouts, the codebook entry for LUT layouts, and the zero-offset code otherwise.
fn kq_code_to_int(code: u32) -> i32 {
//!if HAS_MIN
    return i32(code);
//!elif LUT
    return K_IQ4_NL[code & 0xFu];
//!elif SUB_BITS == 8 && HIGH_BITS == 0
    return extractBits(bitcast<i32>(code), 0u, 8u);
//!else
    return i32(code) - KQ_SIGNED_OFFSET;
//!endif
}

/// Integer weight values of one chunk as two `i8x4` words (byte lane `b` = weight `b`), ready for
/// `dot4I8Packed` against `Q8_1` activations.
fn kq_chunk_i8x4(sb_byte: u32, j: u32, c: u32) -> vec2<u32> {
    let codes = kq_chunk_codes(sb_byte, j, c);
    var words = vec2<u32>(0u);
    for (var b: u32 = 0u; b < 4u; b = b + 1u) {
        words.x = words.x | ((u32(kq_code_to_int(codes.lo[b])) & 0xFFu) << (b * 8u));
        words.y = words.y | ((u32(kq_code_to_int(codes.hi[b])) & 0xFFu) << (b * 8u));
    }
    return words;
}
