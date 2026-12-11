// verification-level: V5
//! Every backend of the byte-scan primitives must match the scalar definition
//! bit-for-bit, and the scalar definition must match the standard library's
//! ASCII predicates.
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_simd::{BLOCK_LEN, ByteClass, ByteSet, SimdBackend};

/// Seed fixed so a failure is reproducible.
const SEED: u64 = 0xB17E_5CA4_0000_A7B2;

/// Random blocks per flavour in the classification fuzz.
const CLASSIFY_BLOCKS: usize = 10_000;

/// Random haystacks in the set-scan fuzz.
const SCAN_CASES: usize = 4_000;

/// Exclusive upper bound on haystack length.
const MAX_HAYSTACK_LEN: usize = 200;

/// Exclusive upper bound on set size (sizes drawn from `1..=8`).
const MAX_SET_SIZE: usize = 8;

/// Least hits and least misses the scan fuzz must produce to be meaningful.
const MIN_SCAN_OUTCOMES: usize = 400;

/// Bytes that hit every class, so structured blocks have short same-class runs.
const REPRESENTATIVES: &[u8] = b"aZ09 \t\x0b\x0c\n\r'!<\x7f\x80\xC3\xFF";

/// The seven variants, for tests that walk the class space.
const ALL_CLASSES: [ByteClass; 7] = [
    ByteClass::Letter,
    ByteClass::Digit,
    ByteClass::Space,
    ByteClass::Newline,
    ByteClass::Quote,
    ByteClass::Symbol,
    ByteClass::NonAscii,
];

/// Low byte of the next draw.
fn next_byte(rng: &mut RomuDuoJrRand) -> u8 {
    let [byte, ..] = rng.next().to_le_bytes();
    byte
}

/// A draw in `0..bound`, from a byte so no fallible narrowing is involved.
fn next_below(rng: &mut RomuDuoJrRand, bound: usize) -> usize {
    usize::from(next_byte(rng)) % bound
}

/// Random class, for the `prev` argument of the boundary mask.
fn next_class(rng: &mut RomuDuoJrRand) -> ByteClass {
    ByteClass::of(next_byte(rng))
}

/// How a random block is shaped.
#[derive(Clone, Copy)]
enum Flavour {
    /// Uniform over all 256 values.
    Mixed,
    /// Every byte `< 0x80`.
    AllAscii,
    /// Every byte `>= 0x80`.
    AllHigh,
    /// Runs of class representatives, so boundaries are sparse and varied.
    Runs,
}

impl Flavour {
    const ALL: [Self; 4] = [Self::Mixed, Self::AllAscii, Self::AllHigh, Self::Runs];

    fn block(self, rng: &mut RomuDuoJrRand) -> [u8; BLOCK_LEN] {
        let mut block = [0u8; BLOCK_LEN];
        match self {
            Self::Mixed => block.fill_with(|| next_byte(rng)),
            Self::AllAscii => block.fill_with(|| next_byte(rng) & 0x7F),
            Self::AllHigh => block.fill_with(|| next_byte(rng) | 0x80),
            Self::Runs => {
                let mut lanes = block.iter_mut();
                let mut remaining = BLOCK_LEN;
                let mut representatives = REPRESENTATIVES
                    .iter()
                    .cycle()
                    .skip(next_below(rng, REPRESENTATIVES.len()));
                while remaining > 0
                    && let Some(&byte) = representatives.next()
                {
                    let run = (1 + next_below(rng, BLOCK_LEN)).min(remaining);
                    for lane in lanes.by_ref().take(run) {
                        *lane = byte;
                    }
                    remaining -= run;
                }
            }
        }
        block
    }
}

/// Standard-library predicates: the oracle for [`ByteClass::of`].
const fn oracle(byte: u8) -> ByteClass {
    if byte.is_ascii_alphabetic() {
        ByteClass::Letter
    } else if byte.is_ascii_digit() {
        ByteClass::Digit
    } else if byte == b'\n' || byte == b'\r' {
        ByteClass::Newline
    } else if byte.is_ascii_whitespace() || byte == 0x0B {
        // `is_ascii_whitespace` excludes vertical tab; the pre-tokenizer does not.
        ByteClass::Space
    } else if byte == b'\'' {
        ByteClass::Quote
    } else if byte.is_ascii() {
        ByteClass::Symbol
    } else {
        ByteClass::NonAscii
    }
}

/// Backends this host can run, the scalar definition first.
fn available_backends() -> Vec<SimdBackend> {
    SimdBackend::compiled()
        .iter()
        .copied()
        .filter(|backend| backend.is_available())
        .collect()
}

#[test]
fn byte_class_of_matches_the_std_predicates_for_every_byte() {
    for byte in u8::MIN..=u8::MAX {
        assert_eq!(
            ByteClass::of(byte),
            oracle(byte),
            "byte {byte:#04x} classified wrongly"
        );
    }
}

#[test]
fn byte_class_codes_are_dense_and_distinct() {
    let codes: Vec<u8> = ALL_CLASSES.iter().map(|class| class.code()).collect();
    let expected: Vec<u8> = (0..7).collect();
    assert_eq!(codes, expected);
}

#[test]
fn backends_classify_and_bound_identically() {
    let mut rng = RomuDuoJrRand::with_seed(SEED);
    let backends = available_backends();

    for flavour in Flavour::ALL {
        for _ in 0..CLASSIFY_BLOCKS {
            let block = flavour.block(&mut rng);
            let prev = next_class(&mut rng);

            let mut reference = [ByteClass::Symbol; BLOCK_LEN];
            SimdBackend::Scalar.classify_block(&block, &mut reference);
            let reference_mask = SimdBackend::Scalar.boundary_mask(&reference, prev);
            let reference_ascii = SimdBackend::Scalar.ascii_only(&block);

            // The scalar definition itself is pinned to the per-byte reference.
            for (&byte, &class) in block.iter().zip(&reference) {
                assert_eq!(class, ByteClass::of(byte));
            }
            assert_eq!(reference_ascii, block.iter().all(u8::is_ascii));

            for &backend in &backends {
                let mut classes = [ByteClass::Symbol; BLOCK_LEN];
                backend.classify_block(&block, &mut classes);
                assert_eq!(
                    classes,
                    reference,
                    "{} classify_block diverged on {block:02x?}",
                    backend.name()
                );

                let mask = backend.boundary_mask(&classes, prev);
                assert_eq!(
                    mask,
                    reference_mask,
                    "{} boundary_mask diverged on {classes:?} after {prev:?}",
                    backend.name()
                );

                let mut fused = [ByteClass::Symbol; BLOCK_LEN];
                let fused_mask = backend.classify_and_boundaries(&block, prev, &mut fused);
                assert_eq!(
                    fused,
                    reference,
                    "{} fused classes diverged",
                    backend.name()
                );
                assert_eq!(
                    fused_mask,
                    reference_mask,
                    "{} fused mask diverged",
                    backend.name()
                );

                assert_eq!(
                    backend.ascii_only(&block),
                    reference_ascii,
                    "{} ascii_only diverged on {block:02x?}",
                    backend.name()
                );
            }
        }
    }
}

#[test]
fn boundary_mask_marks_exactly_the_class_changes() {
    let mut rng = RomuDuoJrRand::with_seed(SEED ^ 1);
    for _ in 0..CLASSIFY_BLOCKS {
        let block = Flavour::Runs.block(&mut rng);
        let prev = next_class(&mut rng);
        let mut classes = [ByteClass::Symbol; BLOCK_LEN];
        SimdBackend::Scalar.classify_block(&block, &mut classes);
        let mask = SimdBackend::Scalar.boundary_mask(&classes, prev);

        let mut last = prev;
        for (lane, &class) in classes.iter().enumerate() {
            let expected = class != last;
            assert_eq!(
                (mask >> lane) & 1 == 1,
                expected,
                "lane {lane} of {classes:?}"
            );
            last = class;
        }
    }
}

#[test]
fn backends_find_first_in_set_identically() {
    let mut rng = RomuDuoJrRand::with_seed(SEED ^ 2);
    let backends = available_backends();
    let mut hits = 0usize;
    let mut misses = 0usize;

    for (_, &flavour) in (0..SCAN_CASES).zip(Flavour::ALL.iter().cycle()) {
        let len = next_below(&mut rng, MAX_HAYSTACK_LEN);
        let mut haystack: Vec<u8> = Vec::with_capacity(len);
        while haystack.len() < len {
            haystack.extend_from_slice(&flavour.block(&mut rng));
        }
        haystack.truncate(len);

        let size = 1 + next_below(&mut rng, MAX_SET_SIZE);
        let members: Vec<u8> = (0..size).map(|_idx| next_byte(&mut rng)).collect();
        let set = ByteSet::new(&members);

        let from = next_below(&mut rng, len + 1);
        let (_, window) = haystack.split_at(from);

        let expected = window.iter().position(|&byte| set.contains(byte));
        match expected {
            Some(_) => hits += 1,
            None => misses += 1,
        }

        for &backend in &backends {
            assert_eq!(
                backend.find_first_in_set(window, &set),
                expected,
                "{} diverged: len {len}, from {from}, set {members:02x?}",
                backend.name()
            );
        }
    }

    // A fuzz that never hits, or never misses, would prove little.
    assert!(hits > MIN_SCAN_OUTCOMES, "only {hits} hits");
    assert!(misses > MIN_SCAN_OUTCOMES, "only {misses} misses");
}

#[test]
fn find_first_in_set_handles_every_block_alignment_of_the_hit() {
    let backends = available_backends();
    let set = ByteSet::new(b"<");
    let mut haystack = vec![b'a'; 3 * BLOCK_LEN + 7];
    for position in 0..haystack.len() {
        haystack.fill(b'a');
        if let Some(slot) = haystack.get_mut(position) {
            *slot = b'<';
        }
        for &backend in &backends {
            assert_eq!(
                backend.find_first_in_set(&haystack, &set),
                Some(position),
                "{} missed the hit at {position}",
                backend.name()
            );
        }
    }
}

#[test]
fn byte_set_membership_is_exact() {
    const SPECIAL_OPENERS: ByteSet = ByteSet::new(b"<[<\xFF\x00");
    assert!(SPECIAL_OPENERS.contains(b'<'));
    assert!(SPECIAL_OPENERS.contains(b'['));
    assert!(SPECIAL_OPENERS.contains(0xFF));
    assert!(SPECIAL_OPENERS.contains(0x00));
    assert!(!SPECIAL_OPENERS.contains(b'>'));
    assert!(!SPECIAL_OPENERS.is_empty());
    let members: Vec<u8> = SPECIAL_OPENERS.members().collect();
    assert_eq!(members, vec![0x00, b'<', b'[', 0xFF]);

    assert!(ByteSet::EMPTY.is_empty());
    assert_eq!(ByteSet::EMPTY.members().count(), 0);
    for &backend in &available_backends() {
        assert_eq!(
            backend.find_first_in_set(b"anything", &ByteSet::EMPTY),
            None
        );
        assert_eq!(backend.find_first_in_set(b"", &SPECIAL_OPENERS), None);
    }
}

#[test]
fn byte_set_membership_is_exact_over_the_whole_byte_range() {
    let all: Vec<u8> = (u8::MIN..=u8::MAX).collect();
    let full = ByteSet::new(&all);
    let (evens, odds): (Vec<u8>, Vec<u8>) = all.iter().partition(|&&byte| byte & 1 == 0);
    let even_set = ByteSet::new(&evens);
    for byte in u8::MIN..=u8::MAX {
        assert!(full.contains(byte), "{byte:#04x} missing from the full set");
        assert_eq!(
            even_set.contains(byte),
            byte & 1 == 0,
            "{byte:#04x} in the even set"
        );
    }
    assert_eq!(even_set.members().collect::<Vec<u8>>(), evens);
    assert!(odds.iter().all(|&byte| !even_set.contains(byte)));
    assert_eq!(full.members().count(), 256);
}

#[test]
fn every_compiled_backend_is_exercised_on_this_host() {
    let names: Vec<&str> = available_backends()
        .iter()
        .map(|backend| backend.name())
        .collect();
    assert!(names.contains(&"scalar"));
    assert!(names.contains(&"wide"));
}
