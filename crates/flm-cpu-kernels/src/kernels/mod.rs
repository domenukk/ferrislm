//! CPU kernel implementations (`L141.B.1`).
//!
//! Every kernel is written once in safe, portable [`wide`] SIMD (`simd`) and lowered by the
//! compiler to the instruction set enabled for the target. The per-tier modules (`avx2`,
//! `avx512`, `vnni`, `neon`) keep the stable public names the dispatch table and callers use;
//! the single platform-specific corner case (`AArch64` `sdot`) lives in `arm_dotprod`.

pub(crate) mod arm_dotprod;
pub(crate) mod arm_int_dot;
pub mod avx2;
pub mod avx2_attention;
pub mod avx2_math;
pub mod avx512;
pub mod gdn_simd;
pub mod neon;
pub(crate) mod quant_dot;
pub mod quant_q8_1;
pub mod scalar;
pub(crate) mod simd;
pub mod strata_q3k;
pub mod tile_bf16;
pub mod tile_gguf;
pub mod tile_q4_0;
pub mod tile_qmv;
pub mod vnni;
pub(crate) mod x86_float;
pub(crate) mod x86_int_dot;
