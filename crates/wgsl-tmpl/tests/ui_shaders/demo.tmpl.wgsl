/*! ---
name: demo
description: demo shader
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - OPTIONAL = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64 }
--- */
alias _ScalarUsed = Scalar;
const _OptUsed: bool = OPTIONAL;
@compute @workgroup_size(WORKGROUP_SIZE)
fn main() {}
