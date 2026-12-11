//! Kernel-family parity test modules shared under `tests/parity.rs`.

/// Shared test fixtures and deterministic RNG for parity tests.
pub(crate) mod common;
pub(crate) use common::*;

mod attention;
mod elementwise;
mod fused;
mod gemv_lora;
mod image_patchify;
mod kda;
mod moe;
mod norm;
mod qgemm;
mod sequence;
mod stft_mel;
