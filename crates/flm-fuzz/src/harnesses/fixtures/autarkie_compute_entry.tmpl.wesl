@compute @workgroup_size(64)
fn entry_main() { let _v = frag_fn(Scalar(1.0)) + Scalar(GAIN); }
