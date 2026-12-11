#![forbid(unsafe_code)]
//! `Autarkie` compile-time typed structure-aware fuzzing traits and deterministic tape cursor (`L110.O.2`, `L182.A`).
//!
//! Provides canonical decision-tape encoding, `LibAFL` `Input` wrappers, exhaustive variant seed
//! generators, and structure-preserving random and crossover mutators.

mod campaign;
mod primitives;

use std::fmt::Debug;

pub use autarkie_derive::Autarkie;
pub use campaign::{
    AutarkieFuzzState, AutarkieGenerator, AutarkieInput, AutarkieMutator, AutarkieRandomMutator,
    AutarkieSpliceMutator, run_autarkie_campaign,
};

/// Default recursion ceiling for `#[derive(Autarkie)]` AST generation.
pub const DEFAULT_AUTARKIE_MAX_DEPTH: usize = 4;

pub(crate) const DEFAULT_VEC_MAX_LEN: usize = 12;
pub(crate) const DEFAULT_STRING_MAX_LEN: usize = 32;
pub(crate) const DEFAULT_TAPE_LEN: usize = 48;
pub(crate) const F32_SCALE_DIVISOR: f32 = 8192.0;
pub(crate) const F32_DENORM_FLOOR: f32 = 1.0e-6;
pub(crate) const F32_CLAMP_ABS: f32 = 4.0;
pub(crate) const F32_MUTATE_STEP: f32 = 0.25;
pub(crate) const F64_SCALE_DIVISOR: f64 = 65536.0;
pub(crate) const F64_DENORM_FLOOR: f64 = 1.0e-9;
pub(crate) const F64_CLAMP_ABS: f64 = 16.0;
pub(crate) const F64_MUTATE_STEP: f64 = 0.25;
pub(crate) const PRINTABLE_ASCII_FIRST: u8 = 0x20;
pub(crate) const PRINTABLE_ASCII_LAST: u8 = 0x7E;
pub(crate) const PRINTABLE_ASCII_COUNT: usize = 95;

const CURSOR_PASS_PRIME: u8 = 29;
const SANITIZER_MAP_LEN: usize = 256;
const SANITIZER_MAP_MASK: usize = 0xFF;

/// Append the canonical 2-byte little-endian decision index consumed by [`AutarkieCursor::next_index`].
pub fn encode_index(out: &mut Vec<u8>, idx: usize, upper_bound: usize) {
    if upper_bound <= 1 {
        return;
    }
    let clamped = idx % upper_bound;
    let raw = match u16::try_from(clamped).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    out.extend_from_slice(&raw.to_le_bytes());
}

/// Deterministic byte cursor driving `#[derive(Autarkie)]` generation and structure-aware mutation
/// directly over canonical `LibAFL` decision tapes without random `seed` scrambling (`L110.O.2`, `L182.A`).
#[derive(Debug, Clone)]
pub struct AutarkieCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
    max_depth: usize,
}

impl<'a> AutarkieCursor<'a> {
    /// Create a new `AutarkieCursor` over `bytes` with [`DEFAULT_AUTARKIE_MAX_DEPTH`].
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            offset: 0,
            max_depth: DEFAULT_AUTARKIE_MAX_DEPTH,
        }
    }

    /// Create a new `AutarkieCursor` over `bytes` with an explicit `max_depth` ceiling for recursive ASTs.
    #[must_use]
    pub const fn with_max_depth(bytes: &'a [u8], max_depth: usize) -> Self {
        Self {
            bytes,
            offset: 0,
            max_depth,
        }
    }

    /// Return the configured maximum recursion depth.
    #[must_use]
    pub const fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Return the number of bytes consumed from this cursor so far.
    #[must_use]
    pub const fn consumed_bytes(&self) -> usize {
        self.offset
    }

    /// Consume the next `u8` verbatim from the canonical decision tape (wrapping deterministically
    /// only when short raw inputs are exhausted).
    pub fn next_u8(&mut self) -> u8 {
        let idx = self.offset;
        self.offset = self.offset.wrapping_add(1);
        if self.bytes.is_empty() {
            0
        } else if let Some(&verbatim) = self.bytes.get(idx) {
            verbatim
        } else {
            let len = self.bytes.len();
            let b = match self.bytes.get(idx % len) {
                Some(&val) => val,
                None => 0,
            };
            let pass_usize = match idx.checked_div(len).as_ref() {
                Some(&val) => val,
                None => 0,
            };
            let pass = match u8::try_from(pass_usize & SANITIZER_MAP_MASK).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            b.wrapping_add(pass.wrapping_mul(CURSOR_PASS_PRIME))
        }
    }

    /// Consume the next `bool`.
    pub fn next_bool(&mut self) -> bool {
        (self.next_u8() & 1) != 0
    }

    /// Consume a bounded index in `0..upper_bound`.
    pub fn next_index(&mut self, upper_bound: usize) -> usize {
        if upper_bound <= 1 {
            return 0;
        }
        usize::from(self.next_u16()) % upper_bound
    }

    /// Consume the next `u16`.
    pub fn next_u16(&mut self) -> u16 {
        u16::from_le_bytes([self.next_u8(), self.next_u8()])
    }

    /// Consume the next `u32`.
    pub fn next_u32(&mut self) -> u32 {
        u32::from_le_bytes([
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
        ])
    }

    /// Consume the next `u64`.
    pub fn next_u64(&mut self) -> u64 {
        u64::from_le_bytes([
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
        ])
    }

    /// Consume the next `usize` (always reading 8 canonical bytes).
    pub fn next_usize(&mut self) -> usize {
        let raw = self.next_u64();
        usize::try_from(raw).unwrap_or_else(|_overflow| {
            let low = match u32::try_from(raw & u64::from(u32::MAX)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            match usize::try_from(low).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }
        })
    }

    /// Consume the next `i8`.
    pub fn next_i8(&mut self) -> i8 {
        i8::from_le_bytes([self.next_u8()])
    }

    /// Consume the next `i16`.
    pub fn next_i16(&mut self) -> i16 {
        i16::from_le_bytes([self.next_u8(), self.next_u8()])
    }

    /// Consume the next `i32`.
    pub fn next_i32(&mut self) -> i32 {
        i32::from_le_bytes([
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
        ])
    }

    /// Consume the next `i64`.
    pub fn next_i64(&mut self) -> i64 {
        i64::from_le_bytes([
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
        ])
    }

    /// Consume a finite, denormal-clamped `f32` in `[-4.0, 4.0]`.
    pub fn next_f32(&mut self) -> f32 {
        let raw_bits = self.next_u32();
        let direct = f32::from_bits(raw_bits);
        if direct.is_finite()
            && (direct == 0.0 || direct.abs() >= F32_DENORM_FLOOR)
            && direct.abs() <= F32_CLAMP_ABS
        {
            if direct == 0.0 { 0.0 } else { direct }
        } else {
            let [b0, b1, ..] = raw_bits.to_le_bytes();
            let low_i16 = i16::from_le_bytes([b0, b1]);
            let val = f32::from(low_i16) / F32_SCALE_DIVISOR;
            if val.abs() < F32_DENORM_FLOOR {
                0.0
            } else {
                val.clamp(-F32_CLAMP_ABS, F32_CLAMP_ABS)
            }
        }
    }

    /// Consume a finite, denormal-clamped `f64` in `[-16.0, 16.0]`.
    pub fn next_f64(&mut self) -> f64 {
        let raw_bits = self.next_u64();
        let direct = f64::from_bits(raw_bits);
        if direct.is_finite()
            && (direct == 0.0 || direct.abs() >= F64_DENORM_FLOOR)
            && direct.abs() <= F64_CLAMP_ABS
        {
            if direct == 0.0 { 0.0 } else { direct }
        } else {
            let [b0, b1, b2, b3, ..] = raw_bits.to_le_bytes();
            let low_i32 = i32::from_le_bytes([b0, b1, b2, b3]);
            let val = f64::from(low_i32) / F64_SCALE_DIVISOR;
            if val.abs() < F64_DENORM_FLOOR {
                0.0
            } else {
                val.clamp(-F64_CLAMP_ABS, F64_CLAMP_ABS)
            }
        }
    }

    /// Consume a bounded printable ASCII `String` of length `0..=max_len`.
    pub fn next_string(&mut self, max_len: usize) -> String {
        let cap = max_len.max(1);
        let len = self.next_index(cap.saturating_add(1));
        let mut out = String::with_capacity(len);
        for _ in 0..len {
            let ch_idx = self.next_index(PRINTABLE_ASCII_COUNT);
            let offset_u8 = match u8::try_from(ch_idx).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let byte = PRINTABLE_ASCII_FIRST.saturating_add(offset_u8);
            out.push(char::from(byte));
        }
        out
    }
}

/// Compile-time structure-aware fuzzing trait derived by `#[derive(Autarkie)]`.
pub trait Autarkie: Sized + Clone + Debug {
    /// Number of compile-time variants (`1` for structs/primitives, `N` for enums).
    const VARIANT_COUNT: usize = 1;

    /// Compile-time table of variant/type names.
    const VARIANT_NAMES: &'static [&'static str] = &[];

    /// Construct a depth-bounded structure-aware instance from `cursor` at recursion `depth`.
    fn generate(cursor: &mut AutarkieCursor<'_>, depth: usize) -> Self;

    /// Mutate `self` in-place preserving structural invariants at recursion `depth`.
    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, depth: usize);

    /// Serialize `self` into its canonical decision tape `out` such that
    /// `Self::generate(&mut AutarkieCursor::with_max_depth(&out, max_depth), 0)` decodes back to `self`.
    fn encode_tape(&self, out: &mut Vec<u8>);

    /// Construct a structure-aware instance starting at root depth `0`.
    fn autarkie_generate(cursor: &mut AutarkieCursor<'_>) -> Self {
        Self::generate(cursor, 0)
    }

    /// Mutate `self` in-place starting at root depth `0`.
    fn autarkie_mutate(&mut self, cursor: &mut AutarkieCursor<'_>) {
        self.mutate(cursor, 0);
    }

    /// Produce deterministic initial seeds covering every compile-time variant of `Self`.
    #[must_use]
    fn exhaustive_variant_seeds() -> Vec<Self> {
        let mut cur = AutarkieCursor::new(&[0_u8, 1, 2, 3]);
        vec![Self::generate(&mut cur, 0)]
    }
}

/// 8-bit `SanitizerCoverage` edge counter map retained for standalone differential unit checks.
#[derive(Debug, Clone)]
pub struct SanitizerCoverage {
    counters: [u8; SANITIZER_MAP_LEN],
}

impl Default for SanitizerCoverage {
    fn default() -> Self {
        Self::new()
    }
}

impl SanitizerCoverage {
    /// Create a zeroed 256-edge 8-bit `SanitizerCoverage` map.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            counters: [0_u8; SANITIZER_MAP_LEN],
        }
    }

    /// Record an edge transition in the 8-bit counter map.
    pub fn record_edge(&mut self, edge_id: usize) {
        if let Some(slot) = self.counters.get_mut(edge_id & SANITIZER_MAP_MASK) {
            *slot = slot.saturating_add(1);
        }
    }

    /// Return the number of covered edges (`counter > 0`).
    #[must_use]
    pub fn covered_edges(&self) -> usize {
        self.counters.iter().filter(|&&c| c > 0).count()
    }

    /// Borrow the underlying 256-edge counter map slice.
    #[must_use]
    pub const fn as_slice(&self) -> &[u8; SANITIZER_MAP_LEN] {
        &self.counters
    }
}
