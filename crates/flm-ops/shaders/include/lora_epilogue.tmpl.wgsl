/*! ---
name: lora_epilogue
description: "Fused LoRA epilogue shared by qmv and rmsnorm_qmv: adds lora_scale times the dot product of the LORA_RANK down-projected activations lora_z[lora_offset ..] with the up-projection row lora_b[out_row, ..] to a finished GEMV row, accumulating in f32 exactly as the CPU reference does. Contract: the including module declares lora_z: array<f32>, lora_b: array<Scalar>, and params.lora_scale / params.lora_offset."
params:
  - LORA_RANK = u32
--- */

/// Returns `acc + lora_scale * dot(lora_z[lora_offset ..], lora_b[out_row, ..])` in f32.
fn lora_epilogue(out_row: u32, acc: f32) -> f32 {
    var lora_dot = 0.0;
    let b_row_base = out_row * LORA_RANK;
    for (var r = 0u; r < LORA_RANK; r = r + 1u) {
        lora_dot = lora_dot + lora_z[params.lora_offset + r] * f32(lora_b[b_row_base + r]);
    }
    return acc + lora_dot * params.lora_scale;
}
