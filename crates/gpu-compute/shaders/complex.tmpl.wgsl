/*! ---
name: complex
description: "Escape-time iteration for the complex quadratic map, spliced in with `//!include 'complex'`."
--- */

fn iterate(c: vec2<f32>, limit: u32) -> u32 {
    var z = vec2<f32>(0.0, 0.0);
    for (var i = 0u; i < limit; i++) {
        z = vec2<f32>(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;
        if (dot(z, z) > 4.0) { return i; }
    }
    return limit;
}
