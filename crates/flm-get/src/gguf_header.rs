//! Lightweight GGUF v2/v3 header summary reader without `mmap` (`L191.A`).
#![forbid(unsafe_code)]

pub use crate::strata_pack::{
    GGML_MXFP4_BLOCK_BYTES, GGML_MXFP4_BLOCK_ELEMS, GGML_TYPE_MXFP4, GgufHeaderSummary,
    ggml_mxfp4_byte_len, ggml_quant_code_label, inspect_gguf_header_summary,
};
