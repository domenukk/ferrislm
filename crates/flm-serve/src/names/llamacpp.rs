//! llama.cpp compatibility parameters and slot states.

#![forbid(unsafe_code)]

/// Default pseudo-random generation seed for llama.cpp.
pub const LLAMACPP_DEFAULT_SEED: u64 = 4_294_967_295;
/// Default top-k candidate cutoff for llama.cpp.
pub const LLAMACPP_DEFAULT_TOP_K: usize = 40;
/// Default top-p nucleus sampling cutoff for llama.cpp.
pub const LLAMACPP_DEFAULT_TOP_P: f32 = 0.95;
/// Total slot count supported by the Flm llama.cpp emulator.
pub const LLAMACPP_TOTAL_SLOTS: usize = 1;
/// Slot state indicating an idle worker slot.
pub const SLOT_STATE_IDLE: usize = 0;
/// Slot state indicating an active generation task.
pub const SLOT_STATE_PROCESSING: usize = 1;
/// Conversion factor from seconds to milliseconds.
pub const MILLIS_PER_SEC_F64: f64 = 1000.0;
