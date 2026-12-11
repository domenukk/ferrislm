//! GGUF multimodal projector (`mmproj-*.gguf`) tensor naming table, metadata parser, and loader
//! (`L145.C.1`, `L208.A`).

#![forbid(unsafe_code)]

mod loader;
mod metadata;
mod namer;

pub(crate) use loader::load_mmproj_from_gguf_file_unregistered;
pub use loader::{
    MmprojPackage, attach_mmproj_gguf_to_model, load_mmproj_from_gguf_file,
    load_mmproj_from_gguf_store,
};
pub use metadata::{MmprojMetadata, parse_mmproj_metadata};
pub use namer::{MmprojTensorNamer, MmprojTensorRole};
