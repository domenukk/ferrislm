// Generated shader bindings (`tests/ui/generated.rs`).
mod generated;
use self::generated::generated::demo;

fn main() {
    let _params = demo::Params::builder()
        .workgroup_size(64)
        .unknown_param(true) // No such field
        .build();
}
