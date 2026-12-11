// Generated shader bindings (`tests/ui/generated.rs`).
mod generated;
use self::generated::generated::demo;

fn main() {
    let _params = demo::Params::builder()
        .scalar(demo::Scalar::I32) // The declared domain is enum(f32, f16)
        .workgroup_size(64)
        .build();
}
