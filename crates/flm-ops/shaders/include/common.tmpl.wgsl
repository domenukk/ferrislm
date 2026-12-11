/*! ---
name: common
description: "Shared mathematical helpers for ferrisLM WGSL kernels"
types:
  - Scalar = enum(f32, f16)
--- */

alias TokenId = u32;
alias Logit = Scalar;

//!include "./activation.tmpl.wgsl" with Scalar = Scalar
