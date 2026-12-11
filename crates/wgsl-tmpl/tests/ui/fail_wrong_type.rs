// Generated shader bindings (`tests/ui/generated.rs`).
mod generated;
use self::generated::generated::demo;

fn main() {
    let _params = demo::Params::builder()
        .workgroup_size(true) // Should be u32
        .build();
}
