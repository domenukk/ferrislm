# `flm-simd`

 <img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Runtime-dispatched SIMD kernels for ferrisLM: the 4-bit affine quantized dot
product that dominates CPU decode, and the byte-scan primitives behind the
tokenizer's ASCII fast path.

## The one guarantee

**Every backend is bit-identical to `scalar`.** The scalar module of each kernel
is the definition; a vector backend is a faster way of computing the same bits,
never an approximation. Parity is enforced by differential tests that run every
compiled backend the host supports against the scalar one on seeded random input
(`tests/`), and for the byte classifier additionally by a compile-time proof over
all 256 bytes.

## 4-bit group dot product

The 4-bit dot product that dominates CPU decode
(`sum of x_i * q_i`, where `q_i` are 4-bit nibbles packed eight to a `u32`) is
_unpack-bound_, not bandwidth-bound. A scalar loop spends eight
shift/mask/convert/multiply/add sequences per packed word; a vector unit does the
same work in six instructions.

## Bit-exactness is a hard requirement

Every backend reproduces the **canonical accumulation order** exactly, so a model
decodes to identical logits on every host, and a parity test can assert bitwise
equality rather than a tolerance:

- eight independent `f32` lanes; lane `j` accumulates elements `j, j+8, j+16, ...`
  in ascending order,
- within each 16-element block the low packed word is accumulated before the high
  packed word,
- lanes are reduced as `((l0+l1)+(l2+l3)) + ((l4+l5)+(l6+l7))`,
- trailing 8-element blocks and the ragged tail are accumulated sequentially into
  that reduced scalar.

This is why the vector kernels use separate multiply and add rather than a fused
multiply-add: an FMA rounds once where the canonical order rounds twice, and the
results would diverge in the last ulp.

## Usage

```rust
use flm_simd::{active_backend, group_dot_u4};

let x = [1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
let packed = [0x7654_3210u32];

// `0x7654_3210` unpacks LSB-first to nibbles 0,1,2,3,4,5,6,7.
let dot = group_dot_u4(&x, &packed);
assert!((dot - 28.0).abs() < f32::EPSILON);

// Which implementation was selected is observable, never silent.
println!("{}", active_backend().name());
```

## Byte-scan primitives (`bytes`)

Blocks are `BLOCK_LEN = 32` bytes: one `ymm` register.

| Function                  | What it computes                                                                                        |
| ------------------------- | ------------------------------------------------------------------------------------------------------- |
| `ByteClass::of(u8)`       | `const fn` scalar reference: `Letter` / `Digit` / `Space` / `Newline` / `Quote` / `Symbol` / `NonAscii` |
| `classify_block`          | one `ByteClass` per byte of a block                                                                     |
| `boundary_mask`           | bit `i` set iff `class[i] != class[i-1]` (`prev` supplies `class[-1]`)                                  |
| `classify_and_boundaries` | both in one pass (spares the vector backends a store/reload)                                            |
| `find_first_in_set`       | offset of the first byte in a `ByteSet`, any haystack length                                            |
| `ascii_only`              | whether a block has no byte `>= 0x80`                                                                   |

AVX2 classifies with a nibble LUT: two `vpshufb` lookups (low and high nibble)
combined with AND into a one-hot "rectangle" mask, two more lookups mapping that to the class
code, and a blend for the no-rectangle case, which is `Symbol` by definition. The
tables are derived by `const fn` from a hand-listed rectangle decomposition, and
an anonymous `const` replays the exact kernel steps for all 256 bytes against
`ByteClass::of` at compile time - a wrong table is a build error, not a test
failure. `find_first_in_set` compares each needle against the block for sets of
up to four members and falls back to the bitset probe beyond that; the ragged
tail is always the scalar loop.

```rust
use flm_simd::{BLOCK_LEN, ByteClass, ByteSet, classify_and_boundaries, find_first_in_set};

const SPECIAL_OPENERS: ByteSet = ByteSet::new(b"<");

let text = *b"Hello, world! It's 2026 and <|im_end|>";
let (blocks, _tail) = text.as_chunks::<BLOCK_LEN>();
let mut classes = [ByteClass::Symbol; BLOCK_LEN];

if let Some(block) = blocks.first() {
    let boundaries = classify_and_boundaries(block, ByteClass::Newline, &mut classes);
    assert_eq!(classes[0], ByteClass::Letter);
    assert_eq!(boundaries & 1, 1); // Newline -> Letter is a class change.
}
assert_eq!(find_first_in_set(&text, &SPECIAL_OPENERS), Some(28));
```

## Backends

| Backend               | Selected when           | Dot product width        | Byte scan width |
| --------------------- | ----------------------- | ------------------------ | --------------- |
| `SimdBackend::Wide`   | default (`wide` vector) | 8 lanes (`wide::f32x8`)  | 32 bytes per op |
| `SimdBackend::Scalar` | canonical reference     | 8 lanes, eight registers | 1 byte per op   |

Selection happens once, on first use, and is cached. Nothing in the hot loop
branches on CPU features. A backend may also be selected directly
(`SimdBackend::Wide.classify_block(..)`) alongside `SimdBackend::Scalar`, which
is bitwise identical by the guarantee above.

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
