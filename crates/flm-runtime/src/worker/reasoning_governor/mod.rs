//! Decode-level reasoning governor: thin re-export over the target-neutral
//! [`flm_engine::reasoning_governor`] Single Source of Truth.

#![forbid(unsafe_code)]

pub use flm_engine::reasoning_governor::*;

#[cfg(test)]
mod tests;
