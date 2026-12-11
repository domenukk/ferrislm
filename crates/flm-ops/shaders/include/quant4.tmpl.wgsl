/*! ---
name: quant4
description: "The 4-bit affine unpack, shared by every quantised GEMV. This is the single most duplicated block in the tree: the eight-nibble unpack was copy-pasted into qmv, gather_qmv, rmsnorm_qmv and swiglu_down_proj, which were then optimised to four different degrees (154 / 112 / 78 / 30 GB/s). One copy, here. See AGENTS.md Golden Rule 19 and DESIGN.md section 6.4. Contract: pure. Reads no bindings, so every kernel can include it regardless of how it names or sources its activations. The caller gathers its own eight activation values -- that gather is the genuinely kernel-specific part (plain load, RMS-scaled load, SwiGLU product) and is the 'prologue' of the decomposition in DESIGN 6.4."
types:
  - Scalar = enum(f32, f16)
--- */

/// Eight activation scalars packed into two 4-wide SIMD vectors.
struct Act8 {
    lo: vec4<Scalar>,
    hi: vec4<Scalar>,
}

/// The two per-word partial sums an affine-quantised dot product needs.
///
/// Kept separate rather than pre-combined because the group-major kernels
/// (`rmsnorm_qmv`) accumulate several words before applying a single scale/bias pair,
/// while the word-major kernels apply them per word.
struct Q4WordDot {
    /// `sum(q[n] * x[n])` over the eight nibbles.
    q_dot: Scalar,
    /// `sum(x[n])`, the coefficient of the per-group bias.
    x_sum: Scalar,
}

/// Unpacks eight LSB-first 4-bit lanes from `packed` and returns `sum(q[n] * x[n])`.
fn q4_word_q_dot(packed: u32, x: Act8) -> Scalar {
    let q_lo = vec4<Scalar>(
        Scalar(packed & 0xFu),
        Scalar((packed >> 4u) & 0xFu),
        Scalar((packed >> 8u) & 0xFu),
        Scalar((packed >> 12u) & 0xFu),
    );
    let q_hi = vec4<Scalar>(
        Scalar((packed >> 16u) & 0xFu),
        Scalar((packed >> 20u) & 0xFu),
        Scalar((packed >> 24u) & 0xFu),
        Scalar((packed >> 28u) & 0xFu),
    );
    return dot(q_lo, x.lo) + dot(q_hi, x.hi);
}

/// Sums the eight activations backing one packed weight word.
fn q4_x_sum(x: Act8) -> Scalar {
    let s = x.lo + x.hi;
    return s.x + s.y + s.z + s.w;
}

/// Unpacks eight LSB-first 4-bit lanes from `packed` and contracts them with `x`.
fn q4_word_dot(packed: u32, x: Act8) -> Q4WordDot {
    return Q4WordDot(q4_word_q_dot(packed, x), q4_x_sum(x));
}

/// Applies a group's affine parameters to accumulated partials.
fn q4_affine(dot: Q4WordDot, scale: Scalar, bias: Scalar) -> Scalar {
    return scale * dot.q_dot + bias * dot.x_sum;
}

/// Unpacks a bf16 value from `word` at `local_byte_offset` (0 or 2 mod 4) and widens to `Scalar`.
fn unpack_bf16_from_u32(word: u32, local_byte_offset: u32) -> Scalar {
    let bits = (word >> ((local_byte_offset & 2u) * 8u)) & 0xFFFFu;
    return Scalar(bitcast<f32>(bits << 16u));
}

/// Unpacks a lossless `bf16x2` `(scale, bias)` word (`scale` in low 16 bits, `bias` in high 16 bits).
fn unpack_bf16x2_f32(sb: u32) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(sb << 16u), bitcast<f32>(sb & 0xFFFF0000u));
}

