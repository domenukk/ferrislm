//! Modular synthetic model checkpoint generators for all supported architecture families.

pub mod bailing;
pub mod builder;
pub mod deepseek;
pub mod gemma;
pub mod llama;
pub mod mixtral;
pub mod qwen;

pub use bailing::TinyBailingSpec;
pub use builder::{
    BYTES_PER_BF16, BYTES_PER_U32, NIBBLES_PER_U32, SyntheticTensor, build_safetensors_bytes,
    packed_cols, push_linear_proj, push_stacked_expert_proj, quant_blocks,
    write_synthetic_checkpoint,
};
pub use deepseek::TinyDeepSeekSpec;
pub use gemma::{GemmaVariant, TinyGemmaSpec};
pub use llama::{LlamaVariant, TinyLlamaSpec};
pub use mixtral::TinyMixtralSpec;
pub use qwen::{QwenVariant, TinyQwenSpec};
