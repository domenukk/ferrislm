/*! ---
name: fp8_e4m3
description: "Decodes one OCP FP8 E4M3 byte to f32, shared by qmv_mxfp4_fp8 (block-scaled FP8 weights) and kv_precision_attn (Fp8E4m3 KV cache). E4M3 has no infinities; the all-ones mantissa at the top exponent is NaN and is clamped to the largest finite magnitude (448) so a poisoned element cannot propagate NaN. Contract: pure."
--- */

/// Decodes the low byte of `byte_val` as FP8 E4M3 (exponent bias 7) into f32.
fn decode_fp8_e4m3(byte_val: u32) -> f32 {
    let u = byte_val & 0xFFu;
    let s = (u >> 7u) & 1u;
    let e = (u >> 3u) & 0x0Fu;
    var m = u & 0x07u;
    if (e == 15u && m == 7u) {
        m = 6u;
    }
    if (e == 0u) {
        if (m == 0u) {
            return 0.0;
        }
        let mag = f32(m) * (1.0 / 512.0);
        if (s != 0u) {
            return -mag;
        }
        return mag;
    }
    let f32_bits = (s << 31u) | ((e + 120u) << 23u) | (m << 20u);
    return bitcast<f32>(f32_bits);
}

/// Element `idx` of an FP8 E4M3 packed u32 word: its byte within the word, decoded and rescaled.
fn decode_fp8_word(word: u32, idx: u32, scale: f32) -> f32 {
    let byte_val = (word >> ((idx & 3u) * 8u)) & 0xFFu;
    return scale * decode_fp8_e4m3(byte_val);
}
