//! Throughput of the byte-scan primitives, scalar versus every vector backend
//! this host can run, over a 64 KiB buffer.
//!
//! Criterion reports bytes per second for each; the `GiB/s` column is the number
//! to compare across backends.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput};
use fast_rands::{Rand, RomuDuoJrRand};
use flm_simd::{BLOCK_LEN, ByteClass, ByteSet, SimdBackend};

/// Bytes scanned per iteration, at the width Criterion's `Throughput` takes.
const BUFFER_BYTES: u64 = 64 * 1024;

/// [`BUFFER_BYTES`] as a buffer length.
const BUFFER_LEN: usize = 64 * 1024;

/// Seed fixed so every run sees the same buffer.
const SEED: u64 = 0x5CA7_B17E_0000_64CB;

/// Alphabet of the text buffer: letters, digits, spaces, newlines, a quote and
/// punctuation - none of which is a needle, so every scan runs to the end.
const TEXT_ALPHABET: &[u8] =
    b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789   \n'.,;:";

/// Needle sets by size; the four-member set is the largest the vector compare handles.
const NEEDLE_SETS: [(&str, ByteSet); 3] = [
    ("1_needle", ByteSet::new(b"<")),
    ("4_needles", ByteSet::new(b"<[{|")),
    ("8_needles", ByteSet::new(b"<[{|>]}~")),
];

/// A buffer of `TEXT_ALPHABET` bytes, roughly what a prompt looks like.
fn text_buffer() -> Vec<u8> {
    let mut rng = RomuDuoJrRand::with_seed(SEED);
    let mut alphabet = TEXT_ALPHABET.iter().copied().cycle();
    let buffer: Vec<u8> = (0..BUFFER_LEN)
        .filter_map(|_byte_idx| {
            let [skip, ..] = rng.next().to_le_bytes();
            alphabet
                .by_ref()
                .nth(usize::from(skip) % TEXT_ALPHABET.len())
        })
        .collect();
    assert_eq!(buffer.len(), BUFFER_LEN, "a cycled alphabet never runs dry");
    buffer
}

/// [`text_buffer`] cut into whole blocks.
fn text_blocks() -> Vec<[u8; BLOCK_LEN]> {
    let buffer = text_buffer();
    let (blocks, tail) = buffer.as_chunks::<BLOCK_LEN>();
    assert!(tail.is_empty(), "64 KiB is a whole number of blocks");
    blocks.to_vec()
}

/// Every backend this host can execute.
fn backends() -> Vec<SimdBackend> {
    SimdBackend::compiled()
        .iter()
        .copied()
        .filter(|backend| backend.is_available())
        .collect()
}

fn bench_classify_block(c: &mut Criterion) {
    let blocks = text_blocks();
    let mut out = [ByteClass::Symbol; BLOCK_LEN];
    let mut group = c.benchmark_group("classify_block");
    group.throughput(Throughput::Bytes(BUFFER_BYTES));
    for backend in backends() {
        group.bench_with_input(
            BenchmarkId::from_parameter(backend.name()),
            &backend,
            |b, &backend| {
                b.iter(|| {
                    for block in &blocks {
                        backend.classify_block(black_box(block), &mut out);
                        black_box(&out);
                    }
                });
            },
        );
    }
    group.finish();
}

fn bench_classify_and_boundaries(c: &mut Criterion) {
    let blocks = text_blocks();
    let mut out = [ByteClass::Symbol; BLOCK_LEN];
    let mut group = c.benchmark_group("classify_and_boundaries");
    group.throughput(Throughput::Bytes(BUFFER_BYTES));
    for backend in backends() {
        group.bench_with_input(
            BenchmarkId::from_parameter(backend.name()),
            &backend,
            |b, &backend| {
                b.iter(|| {
                    let mut prev = ByteClass::Newline;
                    let mut boundaries = 0u32;
                    for block in &blocks {
                        boundaries ^=
                            backend.classify_and_boundaries(black_box(block), prev, &mut out);
                        let [.., last] = out;
                        prev = last;
                    }
                    boundaries
                });
            },
        );
    }
    group.finish();
}

fn bench_boundary_mask(c: &mut Criterion) {
    let classes: Vec<[ByteClass; BLOCK_LEN]> = text_blocks()
        .iter()
        .map(|block| {
            let mut classes = [ByteClass::Symbol; BLOCK_LEN];
            SimdBackend::Scalar.classify_block(block, &mut classes);
            classes
        })
        .collect();
    let mut group = c.benchmark_group("boundary_mask");
    group.throughput(Throughput::Bytes(BUFFER_BYTES));
    for backend in backends() {
        group.bench_with_input(
            BenchmarkId::from_parameter(backend.name()),
            &backend,
            |b, &backend| {
                b.iter(|| {
                    classes.iter().fold(0u32, |acc, block| {
                        acc ^ backend.boundary_mask(black_box(block), ByteClass::Letter)
                    })
                });
            },
        );
    }
    group.finish();
}

fn bench_find_first_in_set(c: &mut Criterion) {
    let buffer = text_buffer();
    let mut group = c.benchmark_group("find_first_in_set");
    group.throughput(Throughput::Bytes(BUFFER_BYTES));
    for (label, set) in NEEDLE_SETS {
        for backend in backends() {
            group.bench_with_input(
                BenchmarkId::new(label, backend.name()),
                &backend,
                |b, &backend| b.iter(|| backend.find_first_in_set(black_box(&buffer), &set)),
            );
        }
    }
    group.finish();
}

fn bench_ascii_only(c: &mut Criterion) {
    let blocks = text_blocks();
    let mut group = c.benchmark_group("ascii_only");
    group.throughput(Throughput::Bytes(BUFFER_BYTES));
    for backend in backends() {
        group.bench_with_input(
            BenchmarkId::from_parameter(backend.name()),
            &backend,
            |b, &backend| {
                b.iter(|| {
                    blocks
                        .iter()
                        .all(|block| backend.ascii_only(black_box(block)))
                });
            },
        );
    }
    group.finish();
}

fn main() {
    let mut c = Criterion::default().configure_from_args();
    bench_classify_block(&mut c);
    bench_classify_and_boundaries(&mut c);
    bench_boundary_mask(&mut c);
    bench_find_first_in_set(&mut c);
    bench_ascii_only(&mut c);
    c.final_summary();
}
