//! Bailing architecture configuration, namer, and adapter.

pub(crate) mod adapter;
pub mod config;
pub(crate) mod namer;

pub use adapter::BailingArch;
pub use config::*;
pub use namer::*;
