//! `OpenAI` `gpt-oss` (`gpt-oss-20b` / `gpt-oss-120b`) architecture adapter (`L190.C`).
//!
//! Supports `MXFP4` `MoE` and alternating sliding-window / full attention.

pub mod adapter;
pub mod namer;

pub use adapter::{ARCH_ID_GPT_OSS, GptOssArch};
pub use namer::{GPT_OSS_NAMER, GptOssNamer};
