//! Configuration structures for models, generation, and quantization.

mod generation;
mod quant;
mod vcs;

pub use generation::{
    DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P, EosTokenConfig, GenerationConfig,
};
pub use quant::{DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE, DEFAULT_QUANT_MODE, QuantConfig};
pub use vcs::GitSshTransportMode;
