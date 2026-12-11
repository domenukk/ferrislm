// verification-level: V5
//! Integration tests for automatic WGSL extension synthesis (`enable f16;`, `enable subgroups;`).
#![cfg(test)]
use wgsl_tmpl::{KnownFragments, Template, WgslExtension, WgslType, validate_source};

const SUBGROUP_FRAGMENT: &str = r"/*! ---
name: lane_reduce
description: Subgroup reduction fragment
types:
  - Scalar = enum(f32, f16)
params:
  - SUBGROUP = bool := false
--- */
fn reduce_lane(x: Scalar) -> Scalar {
//!if SUBGROUP
    return subgroupAdd(x);
//!else
    return x;
//!endif
}
";

#[test]
fn automatically_synthesizes_enable_f16_and_enable_subgroups_only_when_active_code_uses_them() {
    let kernel = r#"/*! ---
name: kernel
description: Root kernel using subgroups via an included fragment
types:
  - Scalar = enum(f32, f16)
params:
  - SUBGROUP = bool := false
--- */
//!include "./include/lane_reduce.tmpl.wgsl" with Scalar = Scalar, SUBGROUP = SUBGROUP

@compute @workgroup_size(64)
fn main(
//!if SUBGROUP
    @builtin(subgroup_invocation_id) _lane_id: u32,
    @builtin(subgroup_size) _sg_size: u32,
//!endif
) {
    let _y = reduce_lane(Scalar(1.0));
}
"#;

    let known = KnownFragments::parse([("include/lane_reduce.tmpl.wgsl", SUBGROUP_FRAGMENT)])
        .expect("fragment header must parse");
    validate_source("kernel.tmpl.wgsl", kernel, &known).expect("kernel must validate");

    // 1. SUBGROUP = false, Scalar = f32 -> neither `enable f16;` nor `enable subgroups;` is emitted.
    let f32_portable = Template::new(kernel)
        .include("lane_reduce", SUBGROUP_FRAGMENT)
        .define_type("Scalar", WgslType::F32)
        .define_bool("SUBGROUP", false)
        .expand()
        .expect("f32 portable expansion must succeed");
    assert!(!f32_portable.contains("enable "));

    // 2. SUBGROUP = true, Scalar = f32 -> `enable subgroups;` is emitted once at the top; no `enable f16;`.
    let f32_subgroup = Template::new(kernel)
        .include("lane_reduce", SUBGROUP_FRAGMENT)
        .define_type("Scalar", WgslType::F32)
        .define_bool("SUBGROUP", true)
        .expand()
        .expect("f32 subgroup expansion must succeed");
    assert!(
        f32_subgroup.starts_with(
            "enable subgroups;
"
        ),
        "expected `enable subgroups;` at module head, got:
{f32_subgroup}"
    );
    assert!(!f32_subgroup.contains("enable f16;"));
    assert_eq!(f32_subgroup.matches("enable subgroups;").count(), 1);

    // 3. SUBGROUP = true, Scalar = f16 -> both `enable f16;` and `enable subgroups;` are emitted
    //    once at the top of the module before `alias` and `const`.
    let f16_subgroup = Template::new(kernel)
        .include("lane_reduce", SUBGROUP_FRAGMENT)
        .define_type("Scalar", WgslType::F16)
        .define_bool("SUBGROUP", true)
        .expand()
        .expect("f16 subgroup expansion must succeed");
    let lines: Vec<&str> = f16_subgroup.lines().collect();
    assert_eq!(lines[0], "enable f16;");
    assert_eq!(lines[1], "enable subgroups;");
    assert!(lines[2].starts_with("const ") || lines[2].starts_with("alias "));
    assert_eq!(f16_subgroup.matches("enable f16;").count(), 1);
    assert_eq!(f16_subgroup.matches("enable subgroups;").count(), 1);
}

#[test]
fn automatically_synthesizes_enable_f16_when_body_uses_f16_type_or_half_literal_without_type_param()
{
    let direct_f16 = r"/*! ---
name: f16_direct
description: Uses f16 directly without a types parameter
--- */
@group(0) @binding(0) var<storage, read_write> output: array<f16>;
@compute @workgroup_size(64)
fn main() {
    output[0] = 2.0h;
}
";
    let expanded = Template::new(direct_f16)
        .expand()
        .expect("direct f16 shader must expand");
    assert!(
        expanded.starts_with(
            "enable f16;
"
        ),
        "expected `enable f16;` at module head, got:
{expanded}"
    );
    assert_eq!(expanded.matches("enable f16;").count(), 1);
}

#[test]
fn does_not_duplicate_existing_enable_directives_or_trigger_on_comments_and_substrings() {
    let already_enabled = r"/*! ---
name: already_enabled
description: Already has comma-separated enable at top
--- */
enable f16, subgroups;
@compute @workgroup_size(64)
fn main() {
    let _x: f16 = subgroupAdd(1.0h);
}
";
    let expanded = Template::new(already_enabled)
        .expand()
        .expect("already_enabled must expand");
    assert_eq!(expanded.matches("enable").count(), 1);

    let comments_and_substrings = r"/*! ---
name: no_false_positive
description: Mentions subgroupAdd and f16 in comments and substring identifiers
--- */
// subgroupAdd(1.0h) and f16 in a comment
/* nested /* subgroupBroadcastFirst(x) */ f16 */
@compute @workgroup_size(64)
fn main() {
    let num_subgroups: u32 = 4u;
    let out_f16: u32 = num_subgroups;
    if out_f16 == 0u {
        return;
    }
}
";
    let expanded_clean = Template::new(comments_and_substrings)
        .expand()
        .expect("no_false_positive must expand");
    assert!(!expanded_clean.contains("enable "));
}

#[test]
fn wgsl_extension_round_trips_all_canonical_spellings() {
    for ext in WgslExtension::ALL {
        assert_eq!(ext.as_str().parse::<WgslExtension>(), Ok(ext));
        assert_eq!(ext.render_directive(), format!("enable {ext};"));
    }
}
