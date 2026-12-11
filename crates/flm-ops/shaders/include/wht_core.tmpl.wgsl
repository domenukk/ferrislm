/*! ---
name: wht_core
description: "Shared Walsh-Hadamard transform (FWHT), SplitMix64 Rademacher signs, and branchless 4-bit/2-bit Gaussian Lloyd-Max codecs for WHT-KV4 (Track L197)."
params:
  - WHT_BLOCK = u32
  - SUBGROUP = bool
--- */

// Deterministic SplitMix64 Rademacher sign words (seed 0x5748544B56345F30, bit 1 = -1.0, bit 0 = +1.0).
// Bit-identical to flm_quant::wht_kv::tables::WHT_RADEMACHER_SIGN_WORDS.
const WHT_RADEMACHER_SIGN_WORDS_0: u32 = 0x79C146A0u;
const WHT_RADEMACHER_SIGN_WORDS_1: u32 = 0xED289B1Du;
const WHT_RADEMACHER_SIGN_WORDS_2: u32 = 0xB4671B94u;
const WHT_RADEMACHER_SIGN_WORDS_3: u32 = 0x1BDB724Cu;

// Exact positive centroids of the symmetric 16-level N(0, 1) Lloyd-Max codebook.
const GAUSS4_M0: f32 = 0.12839504;
const GAUSS4_M1: f32 = 0.3880483;
const GAUSS4_M2: f32 = 0.65675914;
const GAUSS4_M3: f32 = 0.94234043;
const GAUSS4_M4: f32 = 1.2562312;
const GAUSS4_M5: f32 = 1.6180464;
const GAUSS4_M6: f32 = 2.0690172;
const GAUSS4_M7: f32 = 2.7325895;

// Exact positive decision thresholds of the symmetric 16-level N(0, 1) Lloyd-Max codebook.
const GAUSS4_T0: f32 = 0.25822166;
const GAUSS4_T1: f32 = 0.5224037;
const GAUSS4_T2: f32 = 0.79954976;
const GAUSS4_T3: f32 = 1.0992858;
const GAUSS4_T4: f32 = 1.4371388;
const GAUSS4_T5: f32 = 1.8435319;
const GAUSS4_T6: f32 = 2.4008033;

// Exact positive centroids and threshold of the symmetric 4-level N(0, 1) Lloyd-Max sketch codebook.
const GAUSS2_M0: f32 = 0.45278004;
const GAUSS2_M1: f32 = 1.5104176;
const GAUSS2_T0: f32 = 0.9815988;

// Packed WHT-KV4 superblock layout: 64 elems = 2 x 32-elem sub-blocks = 9 u32 words (36 B).
const WHT_KV4_SUBBLOCK_ELEMS: u32 = 32u;
const WHT_KV4_SUPERBLOCK_ELEMS: u32 = 64u;
const WHT_KV4_WORDS_PER_SUBBLOCK: u32 = 4u;
const WHT_KV4_WORDS_PER_SUPERBLOCK: u32 = 9u;
const WHT_KV4_LANES_PER_WORD: u32 = 8u;

// Packed WHT-2bit sketch layout: 128 elems = 2 x 64-elem sub-blocks = 9 u32 words (36 B); 64-elem tail = 5 words.
const WHT_SKETCH_SUBBLOCK_ELEMS: u32 = 64u;
const WHT_SKETCH_SUPERBLOCK_ELEMS: u32 = 128u;
const WHT_SKETCH_WORDS_PER_SUBBLOCK: u32 = 4u;
const WHT_SKETCH_HALF_SUPERBLOCK_WORDS: u32 = 5u;
const WHT_SKETCH_WORDS_PER_SUPERBLOCK: u32 = 9u;
const WHT_SKETCH_LANES_PER_WORD: u32 = 16u;

// Exact 1 / sqrt(B) normalization factors for WHT_BLOCK in {64, 128}.
const WHT_INV_SQRT_64: f32 = 0.125;
const WHT_INV_SQRT_128: f32 = 0.0883883476;

// Shared butterfly tile (256 B at WHT_BLOCK = 64, 512 B at WHT_BLOCK = 128).
var<workgroup> sh_wht: array<f32, WHT_BLOCK>;

/// Returns the deterministic Rademacher sign (+1.0 or -1.0) for `lane` (periodic mod 128).
fn wht_rademacher_sign(lane: u32) -> f32 {
    let idx = lane & 127u;
    let word_idx = idx >> 5u;
    let lo_word = select(
        WHT_RADEMACHER_SIGN_WORDS_0,
        WHT_RADEMACHER_SIGN_WORDS_1,
        (word_idx & 1u) != 0u,
    );
    let hi_word = select(
        WHT_RADEMACHER_SIGN_WORDS_2,
        WHT_RADEMACHER_SIGN_WORDS_3,
        (word_idx & 1u) != 0u,
    );
    let word = select(lo_word, hi_word, (word_idx & 2u) != 0u);
    let bit = (word >> (idx & 31u)) & 1u;
    return select(1.0, -1.0, bit != 0u);
}

/// Branchless 3-level select decode of a 4-bit sign-magnitude Gaussian code (`0..15`).
///
/// Uses zero indexable array loads to prevent VGPR spilling on Mali SG16 and mobile GPUs.
fn decode_gauss4(nibble: u32) -> f32 {
    let b0 = (nibble & 1u) != 0u;
    let b1 = (nibble & 2u) != 0u;
    let b2 = (nibble & 4u) != 0u;
    let sign_pos = (nibble & 8u) != 0u;
    let p01 = select(GAUSS4_M0, GAUSS4_M1, b0);
    let p23 = select(GAUSS4_M2, GAUSS4_M3, b0);
    let p45 = select(GAUSS4_M4, GAUSS4_M5, b0);
    let p67 = select(GAUSS4_M6, GAUSS4_M7, b0);
    let lo = select(p01, p23, b1);
    let hi = select(p45, p67, b1);
    let mag = select(lo, hi, b2);
    return select(-mag, mag, sign_pos);
}

/// Branchless 3-step binary threshold quantizer mapping unit-normal `x` to a 4-bit sign-magnitude code.
fn quantize_gauss4_unit(x: f32) -> u32 {
    let sign_bit = select(0u, 8u, x >= 0.0);
    let ax = abs(x);
    let b2 = ax >= GAUSS4_T3;
    let t_mid = select(GAUSS4_T1, GAUSS4_T5, b2);
    let b1 = ax >= t_mid;
    let t_lo_a = select(GAUSS4_T0, GAUSS4_T2, b1);
    let t_lo_b = select(GAUSS4_T4, GAUSS4_T6, b1);
    let t_lo = select(t_lo_a, t_lo_b, b2);
    let b0 = ax >= t_lo;
    return sign_bit | select(0u, 4u, b2) | select(0u, 2u, b1) | select(0u, 1u, b0);
}

/// Branchless 2-bit sign-magnitude Gaussian sketch decode (`0..3`).
fn decode_gauss2(code2: u32) -> f32 {
    let mag = select(GAUSS2_M0, GAUSS2_M1, (code2 & 1u) != 0u);
    return select(-mag, mag, (code2 & 2u) != 0u);
}

/// Branchless 2-bit sign-magnitude Gaussian sketch quantizer (`0..3`).
fn quantize_gauss2_unit(x: f32) -> u32 {
    let sign_bit = select(0u, 2u, x >= 0.0);
    let mag_bit = select(0u, 1u, abs(x) >= GAUSS2_T0);
    return sign_bit | mag_bit;
}

/// Unpacks lane `0` (low 16 bits) or lane `1` (high 16 bits) of a packed `bf16x2` `u32` word into `f32`.
fn wht_unpack_bf16(word: u32, lane: u32) -> f32 {
    let shift = select(16u, 0u, (lane & 1u) != 0u);
    return bitcast<f32>((word << shift) & 0xFFFF0000u);
}

/// Returns `1 / sqrt(WHT_BLOCK)` for `WHT_BLOCK` in `{64, 128}`.
fn wht_inv_sqrt() -> f32 {
    return select(WHT_INV_SQRT_64, WHT_INV_SQRT_128, WHT_BLOCK == 128u);
}

/// Decodes element `in_sb` (`0..63`) from a single `WHT-KV4` superblock given its scale and nibble word.
fn wht_decode_kv4_from_words(scales_word: u32, nibble_word: u32, in_sb: u32) -> f32 {
    let sub_idx = (in_sb >> 5u) & 1u;
    let sigma = wht_unpack_bf16(scales_word, sub_idx);
    let lane = in_sb & 7u;
    let nibble = (nibble_word >> (lane * 4u)) & 0x0Fu;
    return sigma * decode_gauss4(nibble);
}

/// Cooperative Sylvester FWHT over `sh_wht[0..WHT_BLOCK]`.
///
/// Requires `WORKGROUP_SIZE >= WHT_BLOCK` and that all workgroup threads enter in uniform control flow.
fn wht_butterfly_inplace(
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) {
    var start_h: u32 = 1u;
//!if SUBGROUP
    let sg_pow2 = sg_size >= 8u && (sg_size & (sg_size - 1u)) == 0u;
    if (sg_pow2) {
        let sg_mask = sg_size - 1u;
        let safe_idx = select(0u, tid, tid < WHT_BLOCK);
        var v = select(0.0, sh_wht[safe_idx], tid < WHT_BLOCK);

        let p1 = subgroupShuffleXor(v, 1u & sg_mask);
        v = select(v + p1, p1 - v, (lane_id & 1u) != 0u);
        let p2 = subgroupShuffleXor(v, 2u & sg_mask);
        v = select(v + p2, p2 - v, (lane_id & 2u) != 0u);
        let p4 = subgroupShuffleXor(v, 4u & sg_mask);
        v = select(v + p4, p4 - v, (lane_id & 4u) != 0u);
        start_h = 8u;

        if (sg_size >= 16u && WHT_BLOCK >= 16u) {
            let p8 = subgroupShuffleXor(v, 8u & sg_mask);
            v = select(v + p8, p8 - v, (lane_id & 8u) != 0u);
            start_h = 16u;
        }
        if (sg_size >= 32u && WHT_BLOCK >= 32u) {
            let p16 = subgroupShuffleXor(v, 16u & sg_mask);
            v = select(v + p16, p16 - v, (lane_id & 16u) != 0u);
            start_h = 32u;
        }
        if (sg_size >= 64u && WHT_BLOCK >= 64u) {
            let p32 = subgroupShuffleXor(v, 32u & sg_mask);
            v = select(v + p32, p32 - v, (lane_id & 32u) != 0u);
            start_h = 64u;
        }

        if (tid < WHT_BLOCK) {
            sh_wht[tid] = v;
        }
        workgroupBarrier();
    }
//!endif

    for (var h = start_h; h < WHT_BLOCK; h = h << 1u) {
        var next_v = 0.0;
        if (tid < WHT_BLOCK) {
            let self_v = sh_wht[tid];
            let partner_v = sh_wht[tid ^ h];
            next_v = select(self_v + partner_v, partner_v - self_v, (tid & h) != 0u);
        }
        workgroupBarrier();
        if (tid < WHT_BLOCK) {
            sh_wht[tid] = next_v;
        }
        workgroupBarrier();
    }
}

/// Applies forward orthogonal rotation `R x = B^{-1/2} H_B D_s x` to `sh_wht[0..WHT_BLOCK]`.
fn wht_rotate_sh(
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) {
    if (tid < WHT_BLOCK) {
        sh_wht[tid] = sh_wht[tid] * wht_rademacher_sign(tid);
    }
    workgroupBarrier();
//!if SUBGROUP
    wht_butterfly_inplace(tid, lane_id, sg_size);
//!else
    wht_butterfly_inplace(tid);
//!endif
    if (tid < WHT_BLOCK) {
        sh_wht[tid] = sh_wht[tid] * wht_inv_sqrt();
    }
    workgroupBarrier();
}

/// Applies inverse orthogonal rotation `R^T y = D_s B^{-1/2} H_B y` to `sh_wht[0..WHT_BLOCK]`.
fn wht_unrotate_sh(
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) {
//!if SUBGROUP
    wht_butterfly_inplace(tid, lane_id, sg_size);
//!else
    wht_butterfly_inplace(tid);
//!endif
    if (tid < WHT_BLOCK) {
        sh_wht[tid] = sh_wht[tid] * (wht_inv_sqrt() * wht_rademacher_sign(tid));
    }
    workgroupBarrier();
}
