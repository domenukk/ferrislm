//! Qwen architecture adapter module.

pub(crate) mod adapter;
pub mod deepstack;
pub(crate) mod namer;

pub use adapter::*;
pub use deepstack::*;
pub use namer::*;
