#[test]
fn an_unclosed_frontmatter_block_is_an_error() {
    let known = wgsl_tmpl::KnownFragments::new();
    let err =
        wgsl_tmpl::validate_source("test.tmpl.wgsl", "/*! ---\nname: a\ndescription: b", &known)
            .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UnterminatedHeader
    ));
}

#[test]
fn a_tmpl_wgsl_source_without_frontmatter_is_an_error() {
    let known = wgsl_tmpl::KnownFragments::new();
    let err = wgsl_tmpl::validate_source("test.tmpl.wgsl", "fn main() {}", &known).unwrap_err();
    assert!(matches!(err.kind(), wgsl_tmpl::ErrorKind::MissingHeader));
}

#[test]
fn a_declaration_that_is_not_name_equals_type_is_an_error() {
    let template = "/*! ---\nname: happy\ndescription: A\nwhat\n--- */";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::InvalidHeaderSyntax { .. }
    ));
}

#[test]
fn an_unknown_frontmatter_section_is_an_error() {
    let template = "/*! ---\nname: happy\ndescription: A\nbad:\n  - A = u32\n--- */";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UnknownSection { .. }
    ));
}

#[test]
fn frontmatter_without_name_and_description_is_an_error() {
    let template = "/*! ---\ndescription: missing name\n--- */";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::MissingMetadata { .. }
    ));
}

#[test]
fn a_name_that_disagrees_with_the_file_stem_is_an_error() {
    let template = "/*! ---\nname: wrong\ndescription: A\n--- */";
    let known = wgsl_tmpl::KnownFragments::new();
    let err = wgsl_tmpl::validate_source("test.tmpl.wgsl", template, &known).unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::NameMismatch { .. }
    ));
}

#[test]
fn declaring_the_same_name_twice_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\nparams:\n  - A = u32\n  - A = u32\n--- */\nconst _A: u32 = A;";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::DuplicateDeclaration { .. }
    ));
}

#[test]
fn a_declaration_in_the_wrong_casing_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\ntypes:\n  - camelCase = enum(f32)\n--- */\nalias _C = camelCase;";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::InvalidCasing { .. }
    ));
}

#[test]
fn declaring_a_reserved_wgsl_name_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\ntypes:\n  - Vec4 = enum(f32)\n--- */\nalias _V = Vec4;";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::ReservedName { .. }
    ));
}

#[test]
fn a_param_of_an_unknown_scalar_type_is_an_error() {
    let template =
        "/*! ---\nname: test\ndescription: A\nparams:\n  - A = float\n--- */\nconst _A: f32 = A;";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UnknownParamType { .. }
    ));
}

#[test]
fn a_domain_naming_an_unknown_wgsl_type_is_an_error() {
    let template =
        "/*! ---\nname: test\ndescription: A\ntypes:\n  - A = enum(float)\n--- */\nalias _A = A;";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UnknownDomainType { .. }
    ));
}

#[test]
fn an_empty_enum_domain_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\ntypes:\n  - A = enum()\n--- */";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::EmptyTypeDomain { .. }
    ));
}

#[test]
fn a_default_outside_its_declared_type_range_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\nparams:\n  - N = u32 := -1\n--- */";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::InvalidDefault { .. }
    ));
}

#[test]
fn leaving_a_required_parameter_unbound_is_an_error() {
    let template =
        "/*! ---\nname: test\ndescription: A\nparams:\n  - N = u32\n--- */\nconst _N: u32 = N;";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::MissingBinding { .. }
    ));
}

#[test]
fn binding_a_name_the_template_does_not_declare_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\n--- */";
    let err = wgsl_tmpl::Template::new(template)
        .define_u32("TYPOED_NAME", 1)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UnknownBinding { .. }
    ));
}

#[test]
fn binding_a_type_outside_its_declared_domain_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\ntypes:\n  - Scalar = enum(f32)\n--- */\nalias _S = Scalar;\n";
    let err = wgsl_tmpl::Template::new(template)
        .define_type("Scalar", wgsl_tmpl::WgslType::I32)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::TypeNotInDomain { .. }
    ));
}

#[test]
fn binding_a_value_of_the_wrong_scalar_type_is_an_error() {
    let template =
        "/*! ---\nname: test\ndescription: A\nparams:\n  - N = u32\n--- */\nconst _N: u32 = N;";
    let err = wgsl_tmpl::Template::new(template)
        .define_f32("N", 1.0)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::ValueTypeMismatch { .. }
    ));
}

#[test]
fn cross_namespace_binding_type_param_with_value_setter_is_rejected() {
    let defaulted = "\
/*! ---
name: test
description: A
types:
  - Scalar = enum(f32, f16) := f32
--- */
alias T = Scalar;
";
    let err = wgsl_tmpl::Template::new(defaulted)
        .define_u32("Scalar", 999)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::BindingKindMismatch {
            name,
            expected,
            actual,
        } if name == "Scalar"
            && expected == "type parameter enum(f32, f16)"
            && actual == "a value of type `u32`"
    ));

    let err_with_valid_type = wgsl_tmpl::Template::new(defaulted)
        .define_type("Scalar", wgsl_tmpl::WgslType::F16)
        .define_u32("Scalar", 999)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err_with_valid_type.kind(),
        wgsl_tmpl::ErrorKind::BindingKindMismatch { name, .. } if name == "Scalar"
    ));

    let precompiled = wgsl_tmpl::PrecompiledPoint {
        vulkan_source: "alias Scalar = f32;\n",
        webgpu_source: "alias Scalar = f32;\n",
        wesl_source: None,
        msl_source: None,
        glsl_source: None,
        has_push_constants: false,
    };
    let err_overriding_precompiled = wgsl_tmpl::Template::new(defaulted)
        .with_precompiled(precompiled)
        .define_u32("Scalar", 999)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err_overriding_precompiled.kind(),
        wgsl_tmpl::ErrorKind::BindingKindMismatch { name, .. } if name == "Scalar"
    ));

    let required = "\
/*! ---
name: test
description: A
types:
  - Scalar = enum(f32, f16)
--- */
alias T = Scalar;
";
    for template_with_wrong_setter in [
        wgsl_tmpl::Template::new(required).define_u32("Scalar", 999),
        wgsl_tmpl::Template::new(required).define_i32("Scalar", -1),
        wgsl_tmpl::Template::new(required).define_f32("Scalar", 1.0),
        wgsl_tmpl::Template::new(required).define_bool("Scalar", true),
    ] {
        let err = template_with_wrong_setter.expand().unwrap_err();
        assert!(matches!(
            err.kind(),
            wgsl_tmpl::ErrorKind::BindingKindMismatch { name, .. } if name == "Scalar"
        ));
    }
}

#[test]
fn cross_namespace_binding_value_param_with_type_setter_is_rejected() {
    let defaulted = "\
/*! ---
name: test
description: A
params:
  - WORKGROUP_SIZE = u32 := 64
--- */
const N: u32 = WORKGROUP_SIZE;
";
    let err = wgsl_tmpl::Template::new(defaulted)
        .define_type("WORKGROUP_SIZE", wgsl_tmpl::WgslType::F16)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::BindingKindMismatch {
            name,
            expected,
            actual,
        } if name == "WORKGROUP_SIZE"
            && expected == "value parameter `u32`"
            && actual == "the type `f16`"
    ));

    let err_with_valid_value = wgsl_tmpl::Template::new(defaulted)
        .define_u32("WORKGROUP_SIZE", 128)
        .define_type("WORKGROUP_SIZE", wgsl_tmpl::WgslType::F16)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err_with_valid_value.kind(),
        wgsl_tmpl::ErrorKind::BindingKindMismatch { name, .. } if name == "WORKGROUP_SIZE"
    ));

    let required = "\
/*! ---
name: test
description: A
params:
  - WORKGROUP_SIZE = u32
--- */
const N: u32 = WORKGROUP_SIZE;
";
    let err = wgsl_tmpl::Template::new(required)
        .define_type("WORKGROUP_SIZE", wgsl_tmpl::WgslType::F16)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::BindingKindMismatch {
            name,
            expected,
            actual,
        } if name == "WORKGROUP_SIZE"
            && expected == "value parameter `u32`"
            && actual == "the type `f16`"
    ));
}

#[test]
fn binding_a_non_finite_f32_is_rejected_before_wgsl_emission() {
    let template = "/*! ---\nname: test\ndescription: A\nparams:\n  - SCALE = f32\n--- */\nconst S: f32 = SCALE;\n";
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = wgsl_tmpl::Template::new(template)
            .define_f32("SCALE", bad)
            .expand()
            .unwrap_err();
        assert!(matches!(
            err.kind(),
            wgsl_tmpl::ErrorKind::NonFiniteValue { name, .. } if name == "SCALE"
        ));
    }
}

#[test]
fn passing_with_a_name_the_fragment_does_not_declare_is_an_error() {
    let template =
        "/*! ---\nname: test\ndescription: A\n--- */\n//!include \"fragment\" with X = 1\n";
    let fragment = "/*! ---\nname: fragment\ndescription: fragment\n--- */";
    let err = wgsl_tmpl::Template::new(template)
        .include("fragment", fragment)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UndeclaredIncludeBinding { .. }
    ));
}

#[test]
fn duplicate_include_with_binding_is_an_error() {
    let template =
        "/*! ---\nname: test\ndescription: A\n--- */\n//!include \"fragment\" with X = 1, X = 2\n";
    let fragment = "/*! ---\nname: fragment\ndescription: fragment\nparams:\n  - X = u32\n--- */\nconst _X: u32 = X;\n";
    let err = wgsl_tmpl::Template::new(template)
        .include("fragment", fragment)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::DuplicateIncludeBinding { include, param }
            if include == "fragment" && param == "X"
    ));
}

#[test]
fn passing_with_a_value_that_is_neither_a_literal_nor_in_scope_is_an_error() {
    let template =
        "/*! ---\nname: test\ndescription: A\n--- */\n//!include \"fragment\" with X = X\n";
    let fragment = "/*! ---\nname: fragment\ndescription: fragment\nparams:\n  - X = u32\n--- */\nconst _X: u32 = X;\n";
    let err = wgsl_tmpl::Template::new(template)
        .include("fragment", fragment)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UnresolvableIncludeBinding { .. }
    ));
}

#[test]
fn a_declared_parameter_the_body_never_mentions_is_an_error() {
    let template =
        "/*! ---\nname: test\ndescription: A\nparams:\n  - UNUSED = u32\n--- */\nfn main() {}\n";
    let err = wgsl_tmpl::Template::new(template)
        .define_u32("UNUSED", 1)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UnusedParam { .. }
    ));
}

#[test]
fn a_body_item_shadowing_a_declaration_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\nparams:\n  - PARAM = u32\n--- */\nconst PARAM: u32 = 1u;\n";
    let err = wgsl_tmpl::Template::new(template)
        .define_u32("PARAM", 1)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::RedeclaredParam { .. }
    ));
}

#[test]
fn including_one_fragment_twice_with_different_arguments_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\n--- */\n//!include \"fragment\" with FLAG = true\n//!include \"fragment\" with FLAG = false\n";
    let fragment = "/*! ---\nname: fragment\ndescription: fragment\nparams:\n  - FLAG = bool\n--- */\nconst _F: bool = FLAG;\n";
    let err = wgsl_tmpl::Template::new(template)
        .include("fragment", fragment)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::ConflictingDeclaration { .. }
    ));
}

#[test]
fn a_placeholder_outside_a_panic_message_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\nparams:\n  - WORKGROUP_SIZE = u32\n--- */\nconst _WG: u32 = WORKGROUP_SIZE;\n@workgroup_size({{WORKGROUP_SIZE}})\n";
    let err = wgsl_tmpl::Template::new(template)
        .define_u32("WORKGROUP_SIZE", 1)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::PlaceholderOutsidePanic { .. }
    ));
}

#[test]
fn an_if_on_an_undeclared_name_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\n--- */\n//!if FLAG\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UndeclaredConditionParam { .. }
    ));
}

#[test]
fn a_match_on_an_undeclared_type_parameter_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\n--- */\n//!match Scalar\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UndeclaredTypeParam { .. }
    ));
}

#[test]
fn a_case_naming_a_variant_outside_the_domain_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\ntypes:\n  - Scalar = enum(f32, f16)\n--- */\n//!match Scalar\n//!case i32\n//!endmatch\n";
    let err = wgsl_tmpl::Template::new(template)
        .define_type("Scalar", wgsl_tmpl::WgslType::F32)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UnknownMatchVariant { .. }
    ));
}

#[test]
fn duplicate_case_variants_in_a_match_are_an_error() {
    let same_arm = "/*! ---\nname: test\ndescription: A\ntypes:\n  - Scalar = enum(f32, f16)\n--- */\n//!match Scalar\n//!case f32 | f32\n//!case f16\n//!endmatch\n";
    let err = wgsl_tmpl::Template::new(same_arm)
        .define_type("Scalar", wgsl_tmpl::WgslType::F32)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::DuplicateMatchVariant { param, variant }
            if param == "Scalar" && variant == "f32"
    ));

    let separate_arms = "/*! ---\nname: test\ndescription: A\ntypes:\n  - Scalar = enum(f32, f16)\n--- */\n//!match Scalar\n//!case f32\n//!case f32\n//!case f16\n//!endmatch\n";
    let err = wgsl_tmpl::Template::new(separate_arms)
        .define_type("Scalar", wgsl_tmpl::WgslType::F32)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::DuplicateMatchVariant { param, variant }
            if param == "Scalar" && variant == "f32"
    ));
}

#[test]
fn a_match_that_omits_a_domain_variant_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\ntypes:\n  - Scalar = enum(f32, f16)\n--- */\n//!match Scalar\n//!case f32\n//!endmatch\n";
    let err = wgsl_tmpl::Template::new(template)
        .define_type("Scalar", wgsl_tmpl::WgslType::F32)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::NonExhaustiveMatch { .. }
    ));
}

#[test]
fn reaching_a_panic_directive_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\n--- */\n//!panic \"msg\"\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::ExplicitPanic { .. }
    ));
}

#[test]
fn an_unrecognised_directive_keyword_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\n--- */\n//!foo\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UnknownDirective { .. }
    ));
}

#[test]
fn an_else_with_no_open_block_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\n--- */\n//!else\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(err.kind(), wgsl_tmpl::ErrorKind::DanglingElse));
}

#[test]
fn an_elif_with_no_open_if_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\nparams:\n  - FLAG = bool := true\n--- */\n//!elif FLAG\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(err.kind(), wgsl_tmpl::ErrorKind::DanglingElif));
}

#[test]
fn an_endif_with_no_open_if_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\n--- */\n//!endif\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(err.kind(), wgsl_tmpl::ErrorKind::DanglingEndif));
}

#[test]
fn a_second_else_in_one_block_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\nparams:\n  - FLAG = bool := true\n--- */\n//!if FLAG\n//!else\n//!else\n//!endif\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(err.kind(), wgsl_tmpl::ErrorKind::RepeatedElse));
}

#[test]
fn an_elif_after_the_else_arm_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\nparams:\n  - FLAG = bool := true\n--- */\n//!if FLAG\n//!else\n//!elif FLAG\n//!endif\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(err.kind(), wgsl_tmpl::ErrorKind::ElifAfterElse));
}

#[test]
fn an_if_left_open_at_end_of_file_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\nparams:\n  - FLAG = bool := true\n--- */\n//!if FLAG\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UnterminatedConditional { .. }
    ));
}

#[test]
fn a_case_outside_a_match_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\n--- */\n//!case f32\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(err.kind(), wgsl_tmpl::ErrorKind::DanglingCase));
}

#[test]
fn an_endmatch_with_no_open_match_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\n--- */\n//!endmatch\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(err.kind(), wgsl_tmpl::ErrorKind::DanglingEndMatch));
}

#[test]
fn a_case_after_the_match_else_arm_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\ntypes:\n  - Scalar = enum(f32, f16)\n--- */\n//!match Scalar\n//!else\n//!case f32\n//!endmatch\n";
    let err = wgsl_tmpl::Template::new(template)
        .define_type("Scalar", wgsl_tmpl::WgslType::F32)
        .expand()
        .unwrap_err();
    assert!(matches!(err.kind(), wgsl_tmpl::ErrorKind::CaseAfterElse));
}

#[test]
fn a_match_left_open_at_end_of_file_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\ntypes:\n  - Scalar = enum(f32, f16)\n--- */\n//!match Scalar\n";
    let err = wgsl_tmpl::Template::new(template)
        .define_type("Scalar", wgsl_tmpl::WgslType::F32)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UnterminatedMatch
    ));
}

#[test]
fn including_a_fragment_that_was_not_registered_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\n--- */\n//!include \"missing\"\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UnknownInclude { .. }
    ));
}

#[test]
fn an_unclosed_placeholder_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\n--- */\n//!panic \"{{X\"\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UnterminatedPlaceholder
    ));
}

#[test]
fn an_empty_placeholder_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\n--- */\n//!panic \"{{}}\"\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(err.kind(), wgsl_tmpl::ErrorKind::EmptyPlaceholder));
}

#[test]
fn a_placeholder_naming_a_non_identifier_is_an_error() {
    for msg in ["{{ X-Y }}", "{{123}}"] {
        let template = format!("/*! ---\nname: test\ndescription: A\n--- */\n//!panic \"{msg}\"\n");
        let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
        assert!(matches!(
            err.kind(),
            wgsl_tmpl::ErrorKind::InvalidPlaceholder { .. }
        ));
    }
}

#[test]
fn a_panic_placeholder_naming_no_declaration_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\n--- */\n//!panic \"{{X}}\"\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::UnboundPanicPlaceholder { .. }
    ));
}

#[test]
fn a_stray_close_in_a_panic_message_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\nparams:\n  - WORKGROUP_SIZE = u32 := 64\n--- */\nconst _WG: u32 = WORKGROUP_SIZE;\n//!panic \"size WORKGROUP_SIZE}} is wrong\"\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::StrayPlaceholderClose
    ));
}

#[test]
fn a_stray_close_after_a_well_formed_placeholder_is_an_error() {
    let template = "/*! ---\nname: test\ndescription: A\nparams:\n  - WORKGROUP_SIZE = u32 := 64\n--- */\nconst _WG: u32 = WORKGROUP_SIZE;\n//!panic \"size {{WORKGROUP_SIZE}} is wrong}}\"\n";
    let err = wgsl_tmpl::Template::new(template).expand().unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::StrayPlaceholderClose
    ));
}

#[test]
fn a_source_not_named_tmpl_wgsl_is_an_error() {
    let template = "/*! ---\nname: plain\ndescription: A\n--- */\nfn main() {}\n";
    let known = wgsl_tmpl::KnownFragments::new();
    for unit in ["plain.wgsl", "plain", "plain.txt"] {
        let err = wgsl_tmpl::validate_source(unit, template, &known).unwrap_err();
        assert!(matches!(err.kind(), wgsl_tmpl::ErrorKind::NotATemplate));
    }
}

#[test]
fn an_include_naming_a_plain_wgsl_file_is_an_error() {
    let template =
        "/*! ---\nname: test\ndescription: A\n--- */\n//!include \"./include/reduce.wgsl\"\n";
    let reduce = "/*! ---\nname: reduce\ndescription: A\n--- */\n";
    let known = wgsl_tmpl::KnownFragments::parse([("include/reduce.tmpl.wgsl", reduce)]).unwrap();
    let err = wgsl_tmpl::validate_source("test.tmpl.wgsl", template, &known).unwrap_err();
    assert!(matches!(err.kind(), wgsl_tmpl::ErrorKind::NotATemplate));
}

#[test]
fn an_include_chain_that_returns_to_an_open_fragment_is_a_cycle_error() {
    let kernel = "/*! ---\nname: kernel\ndescription: A\n--- */\n//!include \"a\"\n";
    let a = "/*! ---\nname: a\ndescription: a\n--- */\n//!include \"b\"\n";
    let b = "/*! ---\nname: b\ndescription: b\n--- */\n//!include \"a\"\n";
    let err = wgsl_tmpl::Template::new(kernel)
        .include("a", a)
        .include("b", b)
        .expand()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        wgsl_tmpl::ErrorKind::IncludeCycle { chain } if chain == "a -> b -> a"
    ));
    assert_eq!(err.unit(), "b");
    assert_eq!(err.line(), 5);
}
