//! Unit tests for `wgsl_tmpl::param`.

use super::{
    F16_MAX_FINITE, ScalarType, ScalarValue, UnknownToken, ValueConstraint, ValueError, ValueParam,
    WgslExtension, WgslLanguageExtension, WgslType, WgslTypeSet,
};

#[test]
fn type_sets_track_coverage_of_a_domain() {
    let domain = [
        WgslType::F32,
        WgslType::F16,
        WgslType::U32,
        WgslType::Mat4x4F16,
    ];
    let mut covered = WgslTypeSet::default();
    assert!(!covered.covers(&domain));
    covered.insert(WgslType::F16);
    covered.insert(WgslType::U32);
    covered.insert(WgslType::Mat4x4F16);
    assert!(covered.contains(WgslType::F16));
    assert!(covered.contains(WgslType::Mat4x4F16));
    assert!(!covered.contains(WgslType::Bool));
    assert_eq!(
        covered.missing_from(&domain).collect::<Vec<_>>(),
        [WgslType::F32]
    );
    covered.insert(WgslType::F32);
    assert!(covered.covers(&domain));
    assert!(WgslType::ALL.iter().all(|&ty| ty.bit().is_power_of_two()));
}

#[test]
fn scalar_values_render_as_concrete_wgsl_msl_and_glsl_literals() {
    assert_eq!(ScalarValue::U32(256).to_wgsl_literal(), "256u");
    assert_eq!(ScalarValue::I32(-1).to_wgsl_literal(), "-1i");
    assert_eq!(
        ScalarValue::I32(i32::MIN).to_wgsl_literal(),
        "(-2147483647i - 1i)"
    );
    assert_eq!(
        ScalarValue::I32(i32::MIN).to_msl_literal(),
        "(-2147483647 - 1)"
    );
    assert_eq!(
        ScalarValue::I32(i32::MIN).to_glsl_literal(),
        "(-2147483647 - 1)"
    );
    assert_eq!(ScalarValue::F32(10_000.0).to_wgsl_literal(), "10000.0f");
    assert_eq!(ScalarValue::F32(0.5).to_wgsl_literal(), "0.5f");
    assert_eq!(ScalarValue::F32(0.0).to_wgsl_literal(), "0.0f");
    assert_eq!(ScalarValue::F32(-0.0).to_wgsl_literal(), "-0.0f");
    assert_eq!(ScalarValue::F32(10_000.0).to_msl_literal(), "10000.0f");
    assert_eq!(ScalarValue::F32(10_000.0).to_glsl_literal(), "10000.0f");
    assert_eq!(ScalarValue::F16(1.0).to_wgsl_literal(), "1.0h");
    assert_eq!(ScalarValue::F16(1.0).to_msl_literal(), "1.0h");
    assert_eq!(ScalarValue::F16(1.0).to_glsl_literal(), "1.0hf");
    assert_eq!(ScalarValue::Bool(true).to_wgsl_literal(), "true");
}

#[test]
fn f32_extremes_and_subnormals_round_trip_cleanly() {
    let cases = [
        0.0_f32,
        -0.0_f32,
        1.0_f32,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        -f32::from_bits(1),
    ];
    for val in cases {
        let lit = ScalarValue::F32(val).to_wgsl_literal();
        assert!(lit.ends_with('f'), "expected f suffix for {val:?}: {lit}");
        assert!(!lit.ends_with("ff"), "must not double-suffix: {lit}");
        let parsed = ScalarType::F32
            .parse_value(&lit)
            .unwrap_or_else(|e| panic!("failed to round-trip {lit}: {e}"));
        let ScalarValue::F32(round_tripped) = parsed else {
            panic!("expected F32");
        };
        assert_eq!(
            round_tripped.to_bits(),
            val.to_bits(),
            "bit parity for {lit}"
        );
    }
}

fn rejection(ty: ScalarType, raw: &str) -> ValueError {
    ty.parse_value(raw)
        .expect_err("the literal must be rejected")
}

#[test]
fn u32_and_i32_parse_decimal_and_hex_and_reject_out_of_range() {
    assert_eq!(
        ScalarType::U32.parse_value("256"),
        Ok(ScalarValue::U32(256))
    );
    assert_eq!(
        ScalarType::U32.parse_value("256u"),
        Ok(ScalarValue::U32(256))
    );
    assert_eq!(
        ScalarType::U32.parse_value("0x10"),
        Ok(ScalarValue::U32(16))
    );
    assert_eq!(
        ScalarType::U32.parse_value("0XFF"),
        Ok(ScalarValue::U32(255))
    );
    assert_eq!(
        ScalarType::I32.parse_value("-0x10"),
        Ok(ScalarValue::I32(-16))
    );
    assert_eq!(
        ScalarType::I32.parse_value("-2147483648"),
        Ok(ScalarValue::I32(i32::MIN))
    );
    assert_eq!(
        ScalarType::I32.parse_value("-0x80000000"),
        Ok(ScalarValue::I32(i32::MIN))
    );
    for raw in ["-1", "5000000000", "true", "0x", "+5"] {
        assert_eq!(
            rejection(ScalarType::U32, raw),
            ValueError {
                expected: ScalarType::U32,
                actual: raw.to_owned(),
            }
        );
    }
}

#[test]
fn i32_f32_and_f16_are_width_checked_and_finite() {
    assert_eq!(ScalarType::I32.parse_value("-1"), Ok(ScalarValue::I32(-1)));
    assert_eq!(
        rejection(ScalarType::I32, "3000000000"),
        ValueError {
            expected: ScalarType::I32,
            actual: "3000000000".to_owned(),
        }
    );
    assert_eq!(
        ScalarType::F32.parse_value("1e4"),
        Ok(ScalarValue::F32(10_000.0))
    );
    assert_eq!(
        ScalarType::F16.parse_value("1.5h"),
        Ok(ScalarValue::F16(1.5))
    );
    assert_eq!(
        ScalarType::F16.parse_value("65504.0"),
        Ok(ScalarValue::F16(F16_MAX_FINITE))
    );
    assert!(ScalarType::F16.parse_value("70000.0h").is_err());
    for raw in ["inf", "nan"] {
        assert_eq!(
            rejection(ScalarType::F32, raw),
            ValueError {
                expected: ScalarType::F32,
                actual: raw.to_owned(),
            }
        );
        assert!(ScalarType::F16.parse_value(raw).is_err());
    }
}

#[test]
fn truthiness_follows_md_tmpl() {
    assert!(ScalarValue::Bool(true).is_truthy());
    assert!(!ScalarValue::Bool(false).is_truthy());
    assert!(ScalarValue::U32(1).is_truthy());
    assert!(ScalarValue::I32(-1).is_truthy());
    assert!(ScalarValue::F32(0.5).is_truthy());
    assert!(ScalarValue::F16(0.5).is_truthy());
    for ty in [
        ScalarType::U32,
        ScalarType::I32,
        ScalarType::F32,
        ScalarType::F16,
        ScalarType::Bool,
    ] {
        assert!(!ty.witness().is_truthy(), "{ty}");
    }
}

#[test]
fn values_order_within_a_type_and_not_across() {
    assert_eq!(
        ScalarValue::U32(1).partial_cmp(&ScalarValue::U32(2)),
        Some(core::cmp::Ordering::Less)
    );
    assert_eq!(
        ScalarValue::I32(-1).partial_cmp(&ScalarValue::I32(-1)),
        Some(core::cmp::Ordering::Equal)
    );
    assert_eq!(
        ScalarValue::F32(2.0).partial_cmp(&ScalarValue::F32(1.0)),
        Some(core::cmp::Ordering::Greater)
    );
    assert_eq!(
        ScalarValue::F16(1.0).partial_cmp(&ScalarValue::F16(2.0)),
        Some(core::cmp::Ordering::Less)
    );
    assert_eq!(
        ScalarValue::Bool(false).partial_cmp(&ScalarValue::Bool(true)),
        Some(core::cmp::Ordering::Less)
    );
    assert_eq!(ScalarValue::U32(1).partial_cmp(&ScalarValue::I32(1)), None);
    assert_eq!(
        ScalarValue::F32(f32::NAN).partial_cmp(&ScalarValue::F32(0.0)),
        None
    );
}

#[test]
fn wgsl_types_including_bf16_and_matrices_round_trip() {
    for &ty in WgslType::ALL {
        assert_eq!(ty.as_str().parse::<WgslType>(), Ok(ty));
    }
    assert_eq!("bf16".parse::<WgslType>(), Ok(WgslType::Bf16));
    assert_eq!("bfloat".parse::<WgslType>(), Ok(WgslType::Bf16));
    assert_eq!(WgslType::Bf16.as_msl_str(), "bfloat");
    assert_eq!(WgslType::Bf16.as_glsl_str(), "bfloat16_t");
    assert_eq!(WgslType::Mat4x4F16.as_msl_str(), "half4x4");
    assert_eq!(WgslType::Mat4x4F16.as_glsl_str(), "f16mat4x4");
    assert!(WgslType::Mat4x4F16.requires_f16_enable());
    assert!(!WgslType::Mat4x4F32.requires_f16_enable());
    assert!(WgslType::Vec4F16.requires_f16_enable());
    assert!(!WgslType::Vec4F32.requires_f16_enable());
    assert_eq!(
        "f64".parse::<WgslType>(),
        Err(UnknownToken {
            token: "f64".to_owned()
        })
    );
}

#[test]
fn extensions_and_language_extensions_round_trip() {
    for ext in WgslExtension::ALL {
        assert_eq!(ext.as_str().parse::<WgslExtension>(), Ok(ext));
    }
    assert_eq!(
        WgslExtension::SubgroupMatrix.directive_str(),
        "enable chromium_experimental_subgroup_matrix;"
    );
    for lang in WgslLanguageExtension::ALL {
        assert_eq!(lang.as_str().parse::<WgslLanguageExtension>(), Ok(lang));
    }
    assert_eq!(
        WgslLanguageExtension::Packed4x8IntegerDotProduct.directive_str(),
        "requires packed_4x8_integer_dot_product;"
    );
}

#[test]
fn value_constraints_check_membership_ranges_and_subsets() {
    let enum_c = ValueConstraint::Enum(vec![
        ScalarValue::U32(16),
        ScalarValue::U32(32),
        ScalarValue::U32(64),
    ]);
    assert!(enum_c.accepts(ScalarValue::U32(32)));
    assert!(!enum_c.accepts(ScalarValue::U32(128)));

    let range_c = ValueConstraint::Range {
        min: ScalarValue::U32(1),
        max: ScalarValue::U32(256),
        inclusive_max: true,
    };
    assert!(range_c.accepts(ScalarValue::U32(1)));
    assert!(range_c.accepts(ScalarValue::U32(256)));
    assert!(!range_c.accepts(ScalarValue::U32(0)));
    assert!(!range_c.accepts(ScalarValue::U32(257)));
    assert!(enum_c.is_subset_of(&range_c));
    assert!(!range_c.is_subset_of(&enum_c));

    let vp = ValueParam {
        name: "TILE".to_owned(),
        ty: ScalarType::U32,
        constraint: enum_c,
        default: Some(ScalarValue::U32(32)),
        line: 5,
    };
    assert_eq!(vp.finite_domain().map(|d| d.len()), Some(3));
}

#[test]
fn error_types_implement_std_error_and_display_cleanly() {
    let unknown = "f64".parse::<WgslType>().unwrap_err();
    let unknown_err: &dyn core::error::Error = &unknown;
    assert_eq!(unknown_err.to_string(), "unknown WGSL token \"f64\"");

    let value_err = ScalarType::U32.parse_value("-1").unwrap_err();
    let err_ref: &dyn core::error::Error = &value_err;
    assert_eq!(err_ref.to_string(), "invalid u32 literal \"-1\"");
}

#[test]
fn rust_literals_insert_digit_separators_safely() {
    assert_eq!(ScalarValue::U32(9_999).to_rust_literal(), "9999u32");
    assert_eq!(ScalarValue::U32(10_000).to_rust_literal(), "10_000u32");
    assert_eq!(
        ScalarValue::I32(-1_000_000).to_rust_literal(),
        "-1_000_000i32"
    );
    assert_eq!(ScalarValue::F32(10_000.0).to_rust_literal(), "10_000.0f32");
    assert_eq!(ScalarValue::F32(1.0e-5).to_rust_literal(), "1e-5f32");
}

#[test]
fn type_param_implements_total_order() {
    let a = super::TypeParam {
        name: "Alpha".to_owned(),
        variants: vec![WgslType::F32],
        struct_variants: Vec::new(),
        default: Some(WgslType::F32),
        default_struct: None,
        line: 1,
    };
    let b = super::TypeParam {
        name: "Beta".to_owned(),
        variants: vec![WgslType::F16],
        struct_variants: Vec::new(),
        default: None,
        default_struct: None,
        line: 2,
    };
    assert_eq!(a.cmp(&b), core::cmp::Ordering::Less);
    assert!(b > a);
}
