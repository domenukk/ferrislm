// verification-level: V1
//! Boundary fuzz and numeric overflow tests for `flm-common` (`docs/security_model.md` §2, §7, L25.10, L26.5).
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{Error, RawConfig, Shape, ShapeError};

/// Fills `buf` with pseudo-random bytes, one `next` word per eight bytes.
fn fill_bytes<R: Rand>(rng: &mut R, buf: &mut [u8]) {
    for chunk in buf.chunks_mut(size_of::<u64>()) {
        for (dst, src) in chunk.iter_mut().zip(rng.next().to_le_bytes()) {
            *dst = src;
        }
    }
}

#[test]
fn fuzz_config_json() {
    let mut rng = RomuDuoJrRand::with_seed(0x1337_ABCD_9876_5432);

    // 1. Fuzz on arbitrary byte sequences
    let test_lengths = [0, 1, 5, 10, 32, 64, 128, 512, 2048, 8192];
    for &len in &test_lengths {
        for _ in 0..20 {
            let mut buf = vec![0u8; len];
            fill_bytes(&mut rng, &mut buf);
            let res = RawConfig::from_slice(&buf);
            if let Err(err) = res {
                assert!(matches!(err, Error::Config(_) | Error::Json(_)));
            }
        }
    }

    // 2. Fuzz with mutations on a valid minimal config.json
    let valid_base = r#"{
        "model_type": "flm",
        "architectures": ["FlmForCausalLM"],
        "hidden_size": 2048,
        "num_hidden_layers": 16,
        "vocab_size": 32000,
        "num_attention_heads": 32
    }"#;
    let base_bytes = valid_base.as_bytes();
    assert!(RawConfig::from_slice(base_bytes).is_ok());

    for _ in 0..500 {
        let mut mutated = base_bytes.to_vec();
        let num_mutations = rng.between(1, 4);
        for _ in 0..num_mutations {
            let idx = rng.below_or_zero(mutated.len());
            if let Some(slot) = mutated.get_mut(idx) {
                let [byte_val, ..] = rng.next().to_le_bytes();
                *slot = byte_val;
            }
        }
        let res = RawConfig::from_slice(&mutated);
        if let Err(err) = res {
            assert!(matches!(err, Error::Config(_) | Error::Json(_)));
        }
    }

    // 3. Adversarial and boundary inputs
    let adversarial = [
        "{}",
        "[]",
        r#""string_root""#,
        "1234567890",
        r#"{"hidden_size": -1, "num_hidden_layers": 16, "vocab_size": 32000, "num_attention_heads": 32}"#,
        r#"{"hidden_size": 18446744073709551616, "num_hidden_layers": 16, "vocab_size": 32000, "num_attention_heads": 32}"#,
        r#"{"hidden_size": "2048", "num_hidden_layers": 16, "vocab_size": 32000, "num_attention_heads": 32}"#,
        r#"{"hidden_size": 2048}"#,
        r#"{"architectures": [12345], "hidden_size": 2048, "num_hidden_layers": 16, "vocab_size": 32000, "num_attention_heads": 32}"#,
    ];

    for json_str in adversarial {
        let res = RawConfig::from_slice(json_str.as_bytes());
        if let Err(err) = res {
            assert!(matches!(err, Error::Config(_) | Error::Json(_)));
        }
    }
}

#[test]
fn test_shape_numel_overflow() {
    // 1. Extreme 2D dimension multiplying to > usize::MAX (SEC-05 / L26.5)
    let overflow_dim = (usize::MAX >> 1).saturating_add(1);
    let shape_2d = Shape::new(&[overflow_dim, 2]).expect("valid 2D shape");
    let res_numel = shape_2d.numel();
    assert_eq!(res_numel, Err(ShapeError::NumelOverflow));

    // 2. usize::MAX * 2
    let shape_max = Shape::new(&[usize::MAX, 2]).expect("valid shape");
    assert_eq!(shape_max.numel(), Err(ShapeError::NumelOverflow));

    // 3. Stride overflow
    let res_stride = shape_2d.strides();
    assert!(matches!(res_stride, Err(ShapeError::StrideOverflow { .. })));

    // 4. Byte size calculation overflow
    let shape_ok = Shape::new(&[overflow_dim, 1]).expect("valid shape");
    let res_bytes = shape_ok.byte_size(4); // 4 bytes per element overflows usize
    assert!(matches!(
        res_bytes,
        Err(ShapeError::ByteSizeOverflow { .. })
    ));

    // 5. Too many dimensions (> MAX_DIMS = 6)
    let err_dims = Shape::new(&[1, 2, 3, 4, 5, 6, 7]);
    assert!(matches!(
        err_dims,
        Err(ShapeError::TooManyDimensions { actual: 7, max: 6 })
    ));

    // 6. Scalar / empty shape produces numel = 1 without overflow
    let scalar = Shape::empty();
    assert_eq!(scalar.numel(), Ok(1));
    assert_eq!(scalar.strides(), Ok(Shape::empty()));
    assert_eq!(scalar.byte_size(4), Ok(4));
}
