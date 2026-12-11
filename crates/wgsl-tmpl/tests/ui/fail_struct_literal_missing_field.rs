// Generated shader bindings (`tests/ui/generated.rs`).
mod generated;
use self::generated::generated::demo;

fn main() {
    let params = demo::Params {
        scalar: demo::Scalar::F32,
        workgroup_size: 64,
    };
    assert_eq!(params.workgroup_size, 64);
}
