/*! ---
name: common
description: "Shared helpers, spliced into other shaders with `//!include 'common'`."
--- */

fn saturate(x: f32) -> f32 {
    return clamp(x, 0.0, 1.0);
}

fn scale_by(value: f32, factor: f32) -> f32 {
    return value * factor;
}
