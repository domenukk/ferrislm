//! Memory layout descriptions shared by Rust types and reflected shader types.
//!
//! All layout types (`TypeLayout`, `BindingType`, `ShaderType`, `Scalar`, `ScalarKind`,
//! `BindingInfo`, `ReflectedType`, `ReflectedMember`) are defined centrally in
//! [`crate::layout`] and re-exported here for Vulkan backend ergonomics.

pub use crate::layout::*;
