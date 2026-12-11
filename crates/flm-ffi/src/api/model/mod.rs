#![forbid(unsafe_code)]
//! Model catalogue, downloading, repacking, and lifecycle management API.

/// Model Hub search, sizing, and capability badge inspection.
pub mod hub;
/// Model catalogue listing, downloads, and deletion routines.
pub mod manage;
/// Model selection and eager mounting state.
pub mod select;

pub use hub::*;
pub use manage::*;
pub use select::*;

#[cfg(test)]
mod tests;
