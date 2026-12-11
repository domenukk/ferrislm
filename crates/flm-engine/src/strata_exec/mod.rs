//! High-level `StrataEngine`, `StrataSession`, and `StrataByteSources` re-exports (`L189.A`, `L191.C`).
//!
//! Covers `qwen4exp` Latent Sparse MoE packs in Desktop `ResidentFast` + Vulkan/WebGPU mode,
//! mobile `LowRamStream` (`pread` + double-buffered layer streaming) mode, and `wasm32` `ByteSource`
//! OPFS streaming mode.

#[cfg(not(target_arch = "wasm32"))]
pub use flm_model::strata::write_synthetic_strata_pack;
pub use flm_model::strata::{
    StrataByteSources, StrataExpertFormat, StrataLatentDenseFormat, SyntheticStrataOptions,
    build_synthetic_strata_byte_sources, build_synthetic_strata_pack_files, session::*,
};
