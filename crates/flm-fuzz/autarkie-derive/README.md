# `autarkie-derive`

 <img align="right" src="../../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Procedural macro providing `#[derive(Autarkie)]` for structure-aware fuzzing inputs in [`flm-fuzz`](..), generating deterministic tape serialization (`encode_tape`), bounded input construction (`autarkie_generate`), and exhaustive enum-variant seed generation (`exhaustive_variant_seeds`) with compile-time diagnostics.

## Usage

Import the re-exported derive macro and trait from [`flm-fuzz`](..) (`use flm_fuzz::autarkie::{Autarkie, AutarkieCursor};`) and annotate fuzz input structs or enums with `#[derive(Autarkie)]`:

```rust
let attr = stringify!(#[derive(Autarkie)]);
assert!(attr.contains("Autarkie"));
```

See [`crates/flm-fuzz/README.md`](../README.md) for a runnable end-to-end `Autarkie` tape round-trip example.

## License

Licensed under either of [Apache License, Version 2.0](../../../LICENSE-APACHE) or [MIT license](../../../LICENSE-MIT) at your option.
