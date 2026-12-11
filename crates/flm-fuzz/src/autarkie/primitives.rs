#![forbid(unsafe_code)]
//! Canonical `Autarkie` generation, mutation, and decision-tape serialization implementations
//! for Rust primitives, tuples, fixed arrays, `Option<T>`, `Box<T>`, and `Vec<T>` (`L182.A`).

use super::{
    Autarkie, AutarkieCursor, DEFAULT_STRING_MAX_LEN, DEFAULT_VEC_MAX_LEN, F32_CLAMP_ABS,
    F32_DENORM_FLOOR, F32_MUTATE_STEP, F64_CLAMP_ABS, F64_DENORM_FLOOR, F64_MUTATE_STEP,
    PRINTABLE_ASCII_COUNT, PRINTABLE_ASCII_FIRST, PRINTABLE_ASCII_LAST, encode_index,
};

const STRING_MUTATE_SUFFIX_LEN: usize = 4;

impl Autarkie for bool {
    const VARIANT_COUNT: usize = 2;
    const VARIANT_NAMES: &'static [&'static str] = &["false", "true"];

    fn generate(cursor: &mut AutarkieCursor<'_>, _depth: usize) -> Self {
        cursor.next_bool()
    }

    fn mutate(&mut self, _cursor: &mut AutarkieCursor<'_>, _depth: usize) {
        *self = !*self;
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }

    fn exhaustive_variant_seeds() -> Vec<Self> {
        vec![false, true]
    }
}

impl Autarkie for u8 {
    fn generate(cursor: &mut AutarkieCursor<'_>, _depth: usize) -> Self {
        cursor.next_u8()
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, _depth: usize) {
        *self = self.wrapping_add(cursor.next_u8() | 1);
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        out.push(*self);
    }
}

impl Autarkie for u16 {
    fn generate(cursor: &mut AutarkieCursor<'_>, _depth: usize) -> Self {
        cursor.next_u16()
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, _depth: usize) {
        *self ^= cursor.next_u16() | 1;
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

impl Autarkie for u32 {
    fn generate(cursor: &mut AutarkieCursor<'_>, _depth: usize) -> Self {
        cursor.next_u32()
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, _depth: usize) {
        *self ^= cursor.next_u32() | 1;
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

impl Autarkie for u64 {
    fn generate(cursor: &mut AutarkieCursor<'_>, _depth: usize) -> Self {
        cursor.next_u64()
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, _depth: usize) {
        *self ^= cursor.next_u64() | 1;
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

impl Autarkie for usize {
    fn generate(cursor: &mut AutarkieCursor<'_>, _depth: usize) -> Self {
        cursor.next_usize()
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, _depth: usize) {
        *self ^= cursor.next_usize() | 1;
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        let raw = match u64::try_from(*self).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        out.extend_from_slice(&raw.to_le_bytes());
    }
}

impl Autarkie for i8 {
    fn generate(cursor: &mut AutarkieCursor<'_>, _depth: usize) -> Self {
        cursor.next_i8()
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, _depth: usize) {
        *self = self.wrapping_add(cursor.next_i8() | 1);
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

impl Autarkie for i16 {
    fn generate(cursor: &mut AutarkieCursor<'_>, _depth: usize) -> Self {
        cursor.next_i16()
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, _depth: usize) {
        *self ^= cursor.next_i16() | 1;
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

impl Autarkie for i32 {
    fn generate(cursor: &mut AutarkieCursor<'_>, _depth: usize) -> Self {
        cursor.next_i32()
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, _depth: usize) {
        *self ^= cursor.next_i32() | 1;
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

impl Autarkie for i64 {
    fn generate(cursor: &mut AutarkieCursor<'_>, _depth: usize) -> Self {
        cursor.next_i64()
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, _depth: usize) {
        *self ^= cursor.next_i64() | 1;
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

impl Autarkie for f32 {
    fn generate(cursor: &mut AutarkieCursor<'_>, _depth: usize) -> Self {
        cursor.next_f32()
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, _depth: usize) {
        let candidate =
            (*self + cursor.next_f32() * F32_MUTATE_STEP).clamp(-F32_CLAMP_ABS, F32_CLAMP_ABS);
        *self = if candidate.abs() < F32_DENORM_FLOOR {
            0.0
        } else {
            candidate
        };
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        let canonical = if !self.is_finite() || self.abs() < F32_DENORM_FLOOR {
            0.0_f32
        } else {
            self.clamp(-F32_CLAMP_ABS, F32_CLAMP_ABS)
        };
        out.extend_from_slice(&canonical.to_bits().to_le_bytes());
    }
}

impl Autarkie for f64 {
    fn generate(cursor: &mut AutarkieCursor<'_>, _depth: usize) -> Self {
        cursor.next_f64()
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, _depth: usize) {
        let candidate =
            (*self + cursor.next_f64() * F64_MUTATE_STEP).clamp(-F64_CLAMP_ABS, F64_CLAMP_ABS);
        *self = if candidate.abs() < F64_DENORM_FLOOR {
            0.0
        } else {
            candidate
        };
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        let canonical = if !self.is_finite() || self.abs() < F64_DENORM_FLOOR {
            0.0_f64
        } else {
            self.clamp(-F64_CLAMP_ABS, F64_CLAMP_ABS)
        };
        out.extend_from_slice(&canonical.to_bits().to_le_bytes());
    }
}

impl Autarkie for String {
    fn generate(cursor: &mut AutarkieCursor<'_>, depth: usize) -> Self {
        let parsed = cursor.next_string(DEFAULT_STRING_MAX_LEN);
        if depth > cursor.max_depth() {
            Self::new()
        } else {
            parsed
        }
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, _depth: usize) {
        if self.is_empty() || cursor.next_bool() {
            let suffix = cursor.next_string(STRING_MUTATE_SUFFIX_LEN);
            self.push_str(&suffix);
            if self.len() > DEFAULT_STRING_MAX_LEN {
                let mut cut = DEFAULT_STRING_MAX_LEN;
                while cut > 0 && !self.is_char_boundary(cut) {
                    cut = cut.saturating_sub(1);
                }
                self.truncate(cut);
            }
        } else {
            let mut cut = cursor.next_index(self.len());
            while cut > 0 && !self.is_char_boundary(cut) {
                cut = cut.saturating_sub(1);
            }
            self.truncate(cut);
        }
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        let ascii_bytes: Vec<u8> = self
            .bytes()
            .take(DEFAULT_STRING_MAX_LEN)
            .map(|b| b.clamp(PRINTABLE_ASCII_FIRST, PRINTABLE_ASCII_LAST))
            .collect();
        encode_index(
            out,
            ascii_bytes.len(),
            DEFAULT_STRING_MAX_LEN.saturating_add(1),
        );
        for b in ascii_bytes {
            let ch_idx = usize::from(b.saturating_sub(PRINTABLE_ASCII_FIRST));
            encode_index(out, ch_idx, PRINTABLE_ASCII_COUNT);
        }
    }
}

impl Autarkie for () {
    fn generate(_cursor: &mut AutarkieCursor<'_>, _depth: usize) -> Self {}

    fn mutate(&mut self, _cursor: &mut AutarkieCursor<'_>, _depth: usize) {}

    fn encode_tape(&self, _out: &mut Vec<u8>) {}
}

impl<A: Autarkie, B: Autarkie> Autarkie for (A, B) {
    fn generate(cursor: &mut AutarkieCursor<'_>, depth: usize) -> Self {
        let next = depth.saturating_add(1);
        (A::generate(cursor, next), B::generate(cursor, next))
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, depth: usize) {
        let next = depth.saturating_add(1);
        if cursor.next_bool() {
            self.0.mutate(cursor, next);
        } else {
            self.1.mutate(cursor, next);
        }
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        self.0.encode_tape(out);
        self.1.encode_tape(out);
    }
}

impl<A: Autarkie, B: Autarkie, C: Autarkie> Autarkie for (A, B, C) {
    fn generate(cursor: &mut AutarkieCursor<'_>, depth: usize) -> Self {
        let next = depth.saturating_add(1);
        (
            A::generate(cursor, next),
            B::generate(cursor, next),
            C::generate(cursor, next),
        )
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, depth: usize) {
        let next = depth.saturating_add(1);
        match cursor.next_index(3) {
            0 => self.0.mutate(cursor, next),
            1 => self.1.mutate(cursor, next),
            _ => self.2.mutate(cursor, next),
        }
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        self.0.encode_tape(out);
        self.1.encode_tape(out);
        self.2.encode_tape(out);
    }
}

impl<T: Autarkie, const N: usize> Autarkie for [T; N] {
    fn generate(cursor: &mut AutarkieCursor<'_>, depth: usize) -> Self {
        let next = depth.saturating_add(1);
        std::array::from_fn(|_elem_idx| T::generate(cursor, next))
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, depth: usize) {
        if N == 0 {
            return;
        }
        let idx = cursor.next_index(N);
        if let Some(slot) = self.get_mut(idx) {
            slot.mutate(cursor, depth.saturating_add(1));
        }
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        for elem in self {
            elem.encode_tape(out);
        }
    }
}

impl<T: Autarkie> Autarkie for Option<T> {
    const VARIANT_COUNT: usize = 2;
    const VARIANT_NAMES: &'static [&'static str] = &["None", "Some"];

    fn generate(cursor: &mut AutarkieCursor<'_>, depth: usize) -> Self {
        let want_some = cursor.next_bool();
        if want_some && depth < cursor.max_depth() {
            Some(T::generate(cursor, depth.saturating_add(1)))
        } else {
            None
        }
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, depth: usize) {
        match self {
            Some(inner) if cursor.next_bool() => inner.mutate(cursor, depth.saturating_add(1)),
            Some(_) => *self = None,
            None => *self = Some(T::generate(cursor, depth.saturating_add(1))),
        }
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        match self {
            None => out.push(0),
            Some(inner) => {
                out.push(1);
                inner.encode_tape(out);
            }
        }
    }

    fn exhaustive_variant_seeds() -> Vec<Self> {
        let mut cur = AutarkieCursor::with_max_depth(&[0x3C, 0x7E, 0x19, 0xE1], 1);
        vec![None, Some(T::generate(&mut cur, 1))]
    }
}

impl<T: Autarkie> Autarkie for Box<T> {
    const VARIANT_COUNT: usize = T::VARIANT_COUNT;
    const VARIANT_NAMES: &'static [&'static str] = T::VARIANT_NAMES;

    fn generate(cursor: &mut AutarkieCursor<'_>, depth: usize) -> Self {
        Self::new(T::generate(cursor, depth))
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, depth: usize) {
        (**self).mutate(cursor, depth);
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        (**self).encode_tape(out);
    }

    fn exhaustive_variant_seeds() -> Vec<Self> {
        T::exhaustive_variant_seeds()
            .into_iter()
            .map(Self::new)
            .collect()
    }
}

impl<T: Autarkie> Autarkie for Vec<T> {
    const VARIANT_COUNT: usize = T::VARIANT_COUNT;

    fn generate(cursor: &mut AutarkieCursor<'_>, depth: usize) -> Self {
        let raw_len = cursor.next_index(DEFAULT_VEC_MAX_LEN.saturating_add(1));
        let len = if depth > cursor.max_depth() {
            0
        } else {
            raw_len
        };
        let mut v = Self::with_capacity(len);
        let next = depth.saturating_add(1);
        for _ in 0..len {
            v.push(T::generate(cursor, next));
        }
        v
    }

    fn mutate(&mut self, cursor: &mut AutarkieCursor<'_>, depth: usize) {
        let next = depth.saturating_add(1);
        if self.is_empty() {
            self.push(T::generate(cursor, next));
            return;
        }
        match cursor.next_index(4) {
            0 if self.len() < DEFAULT_VEC_MAX_LEN => {
                self.push(T::generate(cursor, next));
            }
            1 if self.len() > 1 => {
                let idx = cursor.next_index(self.len());
                drop(self.remove(idx));
            }
            _ => {
                let idx = cursor.next_index(self.len());
                if let Some(elem) = self.get_mut(idx) {
                    elem.mutate(cursor, next);
                }
            }
        }
    }

    fn encode_tape(&self, out: &mut Vec<u8>) {
        let count = self.len().min(DEFAULT_VEC_MAX_LEN);
        encode_index(out, count, DEFAULT_VEC_MAX_LEN.saturating_add(1));
        for item in self.iter().take(count) {
            item.encode_tape(out);
        }
    }

    fn exhaustive_variant_seeds() -> Vec<Self> {
        let inner = T::exhaustive_variant_seeds();
        if inner.len() <= 1 {
            vec![inner]
        } else {
            inner.into_iter().map(|elem| vec![elem]).collect()
        }
    }
}
