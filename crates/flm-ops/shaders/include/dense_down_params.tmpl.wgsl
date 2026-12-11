/*! ---
name: dense_down_params
description: "Shared push-constant parameters for single-token dense SwiGLU + 4-bit down-projection in-place accumulate kernels."
--- */

struct DenseDownInplaceParams {
    out_features: u32,
    in_features: u32,
    clip_alpha: f32,
    has_clip: u32,
}

var<push_constant> params: DenseDownInplaceParams;
