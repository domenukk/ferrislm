#![forbid(unsafe_code)]
//! `LibAFL Nautilus` and `#[derive(Autarkie)]` grammar fuzzer for `wgsl-tmpl` WESL templates.
//!
//! Exercises `.tmpl.wesl`, `TargetDialect::Wesl`, `validate_source`, `Template::expand_for`, and
//! `reflect_wgsl_layout` under `NautilusRandomMutator`, `NautilusRecursionMutator`, and
//! `NautilusSpliceMutator`.
//!
//! Verifies:
//! 1. Zero panics across well-formed and adversarial WESL `import` trees, `@if`/`@elif`/`@else`
//!    attributes, nested comments, and `//!include` fragments.
//! 2. Strict `ImportStatement* < GlobalDirective* < GlobalDeclaration*` ordering on every
//!    well-formed `TargetDialect::Wesl` expansion.
//! 3. Deterministic static rejection of `ImportInsideBlock`, `InvalidWeslImport`,
//!    `InvalidWeslCondAttr`, and `DeclarationInWeslCondAttr`.

use std::{str::FromStr, sync::Arc};

use libafl::executors::ExitKind;
use naga::{
    front::wgsl,
    valid::{Capabilities, ValidationFlags, Validator},
};
use serde::{Deserialize, Serialize};
use wesl::{CompileOptions, compile, resolver::VirtualResolver};
use wgsl_parse::syntax::{ModulePath, TranslationUnit};
use wgsl_tmpl::{
    ErrorKind, KnownFragments, ShaderStage, TargetDialect, Template, WgslType, reflect_wgsl_layout,
    validate_source,
};

use crate::{
    autarkie::{Autarkie, run_autarkie_campaign},
    coverage::{CorpusGrowthReport, CoverageRecorder, acquire_non_inproc_test_guard},
    nautilus::{NautilusContext, NautilusInput, NautilusSymbol, run_nautilus_campaign},
};

/// `#[derive(Autarkie)]` WESL import path origin selector.
#[derive(Autarkie, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FuzzWeslOrigin {
    /// `package::`
    Package,
    /// `super::`
    SuperOne,
    /// `super::super::`
    SuperTwo,
    /// `bevy_pbr::`
    ExternalCrate,
}

impl FuzzWeslOrigin {
    const fn as_prefix(self) -> &'static str {
        match self {
            Self::Package => "package::",
            Self::SuperOne => "super::",
            Self::SuperTwo => "super::super::",
            Self::ExternalCrate => "bevy_pbr::",
        }
    }

    const fn arm_index(self) -> usize {
        match self {
            Self::Package => 0,
            Self::SuperOne => 1,
            Self::SuperTwo => 2,
            Self::ExternalCrate => 3,
        }
    }
}

/// `#[derive(Autarkie)]` entry-point shader stage selector.
#[derive(Autarkie, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FuzzWeslStage {
    /// `@compute @workgroup_size(64)`
    Compute,
    /// `@vertex`
    Vertex,
    /// `@fragment`
    Fragment,
}

impl FuzzWeslStage {
    const fn expected_stage(self) -> ShaderStage {
        match self {
            Self::Compute => ShaderStage::Compute,
            Self::Vertex => ShaderStage::Vertex,
            Self::Fragment => ShaderStage::Fragment,
        }
    }
}

/// `#[derive(Autarkie)]` schedule driving well-formed and adversarial `.tmpl.wesl` inputs.
#[derive(Autarkie, Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AutarkieWeslTemplateSpec {
    /// Root import path origin.
    pub origin: FuzzWeslOrigin,
    /// Entry-point stage (`Compute`, `Vertex`, `Fragment`).
    pub stage: FuzzWeslStage,
    /// Whether `Scalar` binds `f16` (requiring synthesized `enable f16;`) or `f32`.
    pub use_f16: bool,
    /// Whether the included fragment contributes an additional `@if(...) import ...;` chain.
    pub include_cond_import: bool,
    /// Whether the shader declares a `public struct` vs `struct` and an `@if(FLAG)` conditional struct.
    pub public_and_cond_structs: bool,
    /// Adversarial mutation selector (`0..=3` well-formed, `4` mid-block `import`, `5` malformed
    /// `import`, `6` invalid `@if` comparison, `7` frontmatter declaration inside `@if`).
    pub mutation_regime: u8,
}

/// Summary telemetry returned by [`run_wesl_tmpl_grammar_fuzz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeslTmplGrammarFuzzReport {
    /// Coverage-guided corpus growth for the `LibAFL Nautilus` CFG stage.
    pub nautilus_growth: CorpusGrowthReport,
    /// Coverage-guided corpus growth for the `#[derive(Autarkie)]` stage.
    pub autarkie_growth: CorpusGrowthReport,
    /// Number of valid `.tmpl.wesl` modules verified for `TranslationUnit` ordering.
    pub valid_modules_verified: usize,
    /// Number of adversarial `.tmpl.wesl` modules cleanly rejected without panic.
    pub adversarial_modules_rejected: usize,
}

/// Builds the `LibAFL Nautilus` context-free grammar generating both well-formed (`WF|...`)
/// and adversarial (`ADV|...`) `.tmpl.wesl` templates.
#[must_use]
pub fn build_wesl_tmpl_nautilus_context() -> NautilusContext {
    let mut ctx = NautilusContext::new(6);
    ctx.add_rule(
        "MODULE",
        vec![
            NautilusSymbol::Terminal("WF|".to_owned()),
            NautilusSymbol::NonTerminal("HEADER".to_owned()),
            NautilusSymbol::NonTerminal("IMPORTS".to_owned()),
            NautilusSymbol::NonTerminal("DIRECTIVE".to_owned()),
            NautilusSymbol::NonTerminal("BODY".to_owned()),
        ],
    );
    ctx.add_rule(
        "MODULE",
        vec![
            NautilusSymbol::Terminal("ADV|".to_owned()),
            NautilusSymbol::NonTerminal("HEADER".to_owned()),
            NautilusSymbol::NonTerminal("ADV_BODY".to_owned()),
        ],
    );
    ctx.add_terminal_rules(
        "HEADER",
        &[
            "/*! ---\nname: fuzz_wesl\ndescription: nautilus wesl\ntypes:\n  - Scalar = enum(f32, f16) := f16\nparams:\n  - GAIN = u32 := 4\ntest-matrix:\n  - { Scalar: f16, GAIN: 4 }\n--- */\n",
        ],
    );
    add_nautilus_import_and_cond_rules(&mut ctx);
    ctx.add_terminal_rules(
        "DIRECTIVE",
        &["", "diagnostic(off, derivative_uniformity);\n"],
    );
    ctx.add_terminal_rules(
        "BODY",
        &[
            include_str!("fixtures/nautilus_compute_body.tmpl.wesl"),
            "struct VOut { @builtin(position) @invariant pos: vec4<f32> }\n@vertex\nfn vs_main() -> VOut { let _g: u32 = GAIN; var o: VOut; o.pos = vec4<f32>(f32(Scalar(1.0))); return o; }\n",
        ],
    );
    ctx.add_terminal_rules(
        "ADV_BODY",
        &[
            "import ::bad::leading;\nconst X: u32 = GAIN;\nalias T = Scalar;\n",
            "import pkg::{};\nconst X: u32 = GAIN;\nalias T = Scalar;\n",
            "@if(GAIN)\nfn f() { var _t: Scalar; }\n",
            "@if(1 == 1)\nfn f() { let _x: u32 = GAIN; var _t: Scalar; }\n",
            "@else(BAD)\nfn f() { let _x: u32 = GAIN; var _t: Scalar; }\n",
            "fn f() {\n    import pkg::inside_fn;\n    let _x: u32 = GAIN; var _t: Scalar;\n}\n",
        ],
    );
    ctx
}

fn add_nautilus_import_and_cond_rules(ctx: &mut NautilusContext) {
    ctx.add_rule(
        "IMPORTS",
        vec![NautilusSymbol::NonTerminal("IMPORT_STMT".to_owned())],
    );
    ctx.add_rule(
        "IMPORTS",
        vec![
            NautilusSymbol::NonTerminal("IMPORT_STMT".to_owned()),
            NautilusSymbol::NonTerminal("IMPORTS".to_owned()),
        ],
    );
    ctx.add_rule(
        "IMPORT_STMT",
        vec![
            NautilusSymbol::NonTerminal("COND_ATTR".to_owned()),
            NautilusSymbol::NonTerminal("VIS".to_owned()),
            NautilusSymbol::Terminal("import ".to_owned()),
            NautilusSymbol::NonTerminal("ORIGIN".to_owned()),
            NautilusSymbol::NonTerminal("IMPORT_TREE".to_owned()),
            NautilusSymbol::Terminal(";\n".to_owned()),
        ],
    );
    ctx.add_terminal_rules("VIS", &["", "public ", "private "]);
    ctx.add_terminal_rules(
        "ORIGIN",
        &["package::", "super::", "super::super::", "bevy_pbr::"],
    );
    ctx.add_terminal_rules(
        "IMPORT_TREE",
        &[
            "math::lerp",
            "math::lerp as fast_lerp",
            "io::{VertexOut, FragOut as Out,}",
            "deep::{a::x, b::{y, z as w}}",
        ],
    );
    ctx.add_terminal_rules("COND_ATTR", &[""]);
    ctx.add_rule(
        "COND_ATTR",
        vec![
            NautilusSymbol::Terminal("@if(".to_owned()),
            NautilusSymbol::NonTerminal("FEAT_EXPR".to_owned()),
            NautilusSymbol::Terminal(")\n".to_owned()),
        ],
    );
    ctx.add_terminal_rules("FEAT_EXPR", &["FEAT_A", "!FEAT_B", "true"]);
    ctx.add_rule(
        "FEAT_EXPR",
        vec![
            NautilusSymbol::Terminal("(".to_owned()),
            NautilusSymbol::NonTerminal("FEAT_EXPR".to_owned()),
            NautilusSymbol::Terminal(" && ".to_owned()),
            NautilusSymbol::NonTerminal("FEAT_EXPR".to_owned()),
            NautilusSymbol::Terminal(")".to_owned()),
        ],
    );
}

/// Runs a combined `LibAFL Nautilus` + `#[derive(Autarkie)]` fuzz campaign over `wgsl-tmpl` WESL support.
///
/// # Errors
///
/// Returns an error if the underlying `LibAFL` campaign fails to initialize or execute.
///
/// # Panics
///
/// Panics if a well-formed WESL input fails validation/ordering or an adversarial input passes.
pub fn run_wesl_tmpl_grammar_fuzz(
    seed: u64,
    iterations: usize,
) -> Result<WeslTmplGrammarFuzzReport, libafl::Error> {
    let half = (iterations >> 1).max(8);
    let second = iterations.saturating_sub(half).max(8);
    let ctx = Arc::new(build_wesl_tmpl_nautilus_context());
    let empty_known = KnownFragments::new();

    let mut valid_modules_verified = 0_usize;
    let mut adversarial_modules_rejected = 0_usize;

    let nautilus_growth = run_nautilus_campaign(
        seed ^ 0x5745_534C_0001_u64,
        &ctx,
        "MODULE",
        5,
        half,
        |tree: &NautilusInput, cov: &CoverageRecorder| {
            eval_nautilus_wesl_input(
                tree,
                cov,
                &empty_known,
                &mut valid_modules_verified,
                &mut adversarial_modules_rejected,
            )
        },
    )?;

    let autarkie_growth = run_autarkie_campaign::<AutarkieWeslTemplateSpec, _>(
        seed ^ 0x5745_534C_0002_u64,
        second,
        |spec: &AutarkieWeslTemplateSpec, cov: &CoverageRecorder| {
            eval_autarkie_wesl_spec(
                spec,
                cov,
                &mut valid_modules_verified,
                &mut adversarial_modules_rejected,
            )
        },
    )?;

    {
        let _guard = acquire_non_inproc_test_guard();
        assert!(nautilus_growth.nonzero_map_edges > 0);
        assert!(autarkie_growth.nonzero_map_edges > 0);
        assert!(valid_modules_verified > 0);
        assert!(adversarial_modules_rejected > 0);
    }

    Ok(WeslTmplGrammarFuzzReport {
        nautilus_growth,
        autarkie_growth,
        valid_modules_verified,
        adversarial_modules_rejected,
    })
}

fn eval_nautilus_wesl_input(
    tree: &NautilusInput,
    cov: &CoverageRecorder,
    empty_known: &KnownFragments,
    valid_modules_verified: &mut usize,
    adversarial_modules_rejected: &mut usize,
) -> ExitKind {
    let rendered = tree.unparse();
    cov.record_value_bucket(1, u64::try_from(tree.node_count()).unwrap_or(1));
    if let Some(wf_src) = rendered.strip_prefix("WF|") {
        cov.record_branch(2, 0);
        let val_res = validate_source("fuzz_wesl.tmpl.wesl", wf_src, empty_known);
        assert!(
            val_res.is_ok(),
            "Nautilus WF WESL failed validate_source: {val_res:?}\n{wf_src}"
        );
        let exp_res = Template::new(wf_src.to_owned()).expand_for(TargetDialect::Wesl);
        assert!(
            exp_res.is_ok(),
            "Nautilus WF WESL failed expand_for: {exp_res:?}\n{wf_src}"
        );
        match exp_res {
            Ok(expanded) => {
                assert_wesl_ordering(expanded.as_str(), false);
                let _layout = reflect_wgsl_layout(expanded.as_str());
            }
            Err(err) => {
                tracing::warn!(error = %err, "Nautilus WF WESL unexpectedly failed expand_for");
                return ExitKind::Crash;
            }
        }
        *valid_modules_verified = valid_modules_verified.saturating_add(1);
    } else {
        let adv_src = rendered.strip_prefix("ADV|").unwrap_or(&rendered);
        cov.record_branch(2, 1);
        let res = validate_source("fuzz_wesl.tmpl.wesl", adv_src, empty_known);
        assert!(
            res.is_err(),
            "Nautilus ADV WESL unexpectedly passed validation:\n{adv_src}"
        );
        *adversarial_modules_rejected = adversarial_modules_rejected.saturating_add(1);
    }
    ExitKind::Ok
}

fn eval_autarkie_wesl_spec(
    spec: &AutarkieWeslTemplateSpec,
    cov: &CoverageRecorder,
    valid_modules_verified: &mut usize,
    adversarial_modules_rejected: &mut usize,
) -> ExitKind {
    cov.record_branch(10, spec.origin.arm_index());
    let regime = spec.mutation_regime % 8;
    cov.record_branch(11, usize::from(regime));
    let (frag, root) = render_autarkie_wesl_pair(spec, regime);
    let Ok(known) = KnownFragments::parse([("include/frag.tmpl.wesl", frag.as_str())]) else {
        return ExitKind::Crash;
    };

    if regime <= 3 {
        let val_res = validate_source("fuzz_wesl.tmpl.wesl", &root, &known);
        assert!(
            val_res.is_ok(),
            "Autarkie well-formed WESL failed: {val_res:?}\n{root}"
        );
        let scalar = if spec.use_f16 {
            WgslType::F16
        } else {
            WgslType::F32
        };
        let exp_res = Template::new(root)
            .include("frag", frag)
            .define_type("Scalar", scalar)
            .expand_for(TargetDialect::Wesl);
        assert!(
            exp_res.is_ok(),
            "Autarkie WESL expand_for failed: {exp_res:?}"
        );
        match exp_res {
            Ok(expanded) => {
                assert_wesl_ordering(expanded.as_str(), true);
                let reflected = reflect_wgsl_layout(expanded.as_str());
                assert_eq!(
                    reflected.entry_point_stages,
                    vec![("entry_main".to_owned(), spec.stage.expected_stage())]
                );
                assert!(
                    !reflected
                        .structs
                        .iter()
                        .any(|s| s.wgsl_name == "CondLayout"),
                    "conditional struct must never emit #[repr(C)] mirror"
                );
            }
            Err(err) => {
                tracing::warn!(error = %err, "Autarkie WF WESL unexpectedly failed expand_for");
                return ExitKind::Crash;
            }
        }
        *valid_modules_verified = valid_modules_verified.saturating_add(1);
    } else {
        let res = validate_source("fuzz_wesl.tmpl.wesl", &root, &known);
        let Err(err) = res else {
            return ExitKind::Crash;
        };
        match regime {
            4 => {
                assert!(matches!(err.kind(), ErrorKind::ImportInsideBlock { .. }));
                let upstream = TranslationUnit::from_str(&root);
                assert!(
                    upstream.is_err(),
                    "wgsl-parse must reject block-scoped import:\n{root}"
                );
                let Err(up_err) = upstream else {
                    return ExitKind::Crash;
                };
                assert_ne!(up_err.to_string(), "");
            }
            5 => {
                assert!(matches!(err.kind(), ErrorKind::InvalidWeslImport { .. }));
                let upstream = TranslationUnit::from_str(&root);
                assert!(
                    upstream.is_err(),
                    "wgsl-parse must reject malformed import:\n{root}"
                );
                let Err(up_err) = upstream else {
                    return ExitKind::Crash;
                };
                assert_ne!(up_err.to_string(), "");
            }
            6 => {
                assert!(matches!(err.kind(), ErrorKind::InvalidWeslCondAttr { .. }));
                let upstream_rejected = match TranslationUnit::from_str(&root) {
                    Err(parse_err) => !parse_err.to_string().is_empty(),
                    Ok(ast) => {
                        let Ok(mp) = ModulePath::from_str("package::main") else {
                            return ExitKind::Crash;
                        };
                        let mut resolver = VirtualResolver::new();
                        resolver.add_translation_unit(mp.clone(), ast);
                        let opts = CompileOptions {
                            imports: false,
                            strip: false,
                            validate: false,
                            ..CompileOptions::default()
                        };
                        match compile(&mp, &opts, &resolver) {
                            Err(wesl_err) => !wesl_err.to_string().is_empty(),
                            Ok(_unexpected) => false,
                        }
                    }
                };
                assert!(upstream_rejected, "wesl must reject malformed @if:\n{root}");
            }
            _ => assert!(matches!(
                err.kind(),
                ErrorKind::DeclarationInWeslCondAttr { .. }
            )),
        }
        *adversarial_modules_rejected = adversarial_modules_rejected.saturating_add(1);
    }
    ExitKind::Ok
}

fn assert_wesl_ordering(expanded: &str, validate_wesl_semantics: bool) {
    if let (Some(last_imp), Some(first_decl)) =
        (expanded.rfind("import "), expanded.find("alias Scalar"))
    {
        assert!(
            last_imp < first_decl,
            "import appeared after alias declaration:\n{expanded}"
        );
        if let Some(first_en) = expanded.find("enable ") {
            assert!(
                last_imp < first_en && first_en < first_decl,
                "enable directive out of order:\n{expanded}"
            );
        }
    }

    // Differential compiler oracle: parse into upstream `wgsl_parse` AST, run `wesl::compile`,
    // and validate the resulting WGSL with `naga::valid::Validator`.
    let verdict = check_wesl_differential_oracle(expanded, validate_wesl_semantics);
    let violation = match &verdict {
        Ok(()) => "",
        Err(detail) => detail.as_str(),
    };
    assert!(verdict.is_ok(), "{violation}");
}

/// Runs the upstream `wgsl-parse` -> `wesl::compile` -> `naga` validation chain over `expanded`.
///
/// Returns the rendered rejection diagnostic of the first upstream stage that refuses the module.
fn check_wesl_differential_oracle(
    expanded: &str,
    validate_wesl_semantics: bool,
) -> Result<(), String> {
    let ast = TranslationUnit::from_str(expanded)
        .map_err(|err| format!("wgsl-parse 0.6.0 rejected expanded WESL: {err}\n{expanded}"))?;
    let main_path = ModulePath::from_str("package::main")
        .map_err(|err| format!("invalid module path: {err}"))?;
    let mut resolver = VirtualResolver::new();
    resolver.add_translation_unit(main_path.clone(), ast);
    let opts = CompileOptions {
        imports: false,
        strip: false,
        validate: validate_wesl_semantics,
        ..CompileOptions::default()
    };
    let linked = compile(&main_path, &opts, &resolver)
        .map_err(|err| format!("wesl 0.6.0 rejected expanded WESL: {err}\n{expanded}"))?
        .to_string();
    let module = wgsl::parse_str(&linked).map_err(|err| {
        format!(
            "naga 30.0.2 rejected wesl-lowered WGSL:\n{}\n{linked}",
            err.emit_to_string(&linked)
        )
    })?;
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16);
    match validator.validate(&module) {
        Ok(_module_info) => Ok(()),
        Err(err) => Err(format!(
            "naga validator rejected wesl-lowered WGSL: {err:?}\n{linked}"
        )),
    }
}

fn render_autarkie_wesl_pair(spec: &AutarkieWeslTemplateSpec, regime: u8) -> (String, String) {
    let cond_imp = if spec.include_cond_import {
        "@if(FOG_LAYER)\nimport bevy_pbr::fog::apply_fog;\n@else\nimport package::fallback::apply_fog;\n"
    } else {
        "import package::common::helper_val;\n"
    };
    let frag = format!(
        "/*! ---\nname: frag\ndescription: frag\ntypes:\n  - Scalar = enum(f32, f16)\n--- */\n{cond_imp}fn frag_fn(v: Scalar) -> Scalar {{ return v; }}\n"
    );

    let vis = if spec.public_and_cond_structs {
        "public "
    } else {
        ""
    };
    let cond_struct = if spec.public_and_cond_structs {
        "struct CondLayout { @if(EXTRA_FIELD) extra: u32, base: u32 }\n"
    } else {
        ""
    };
    let entry = match spec.stage {
        FuzzWeslStage::Compute => include_str!("fixtures/autarkie_compute_entry.tmpl.wesl"),
        FuzzWeslStage::Vertex => {
            "@vertex\nfn entry_main() -> @builtin(position) vec4<f32> { let _v = frag_fn(Scalar(1.0)); return vec4<f32>(f32(GAIN)); }\n"
        }
        FuzzWeslStage::Fragment => {
            "@fragment\nfn entry_main() -> @location(0) vec4<f32> { let _v = frag_fn(Scalar(1.0)); return vec4<f32>(f32(GAIN)); }\n"
        }
    };

    let anomaly = match regime {
        0..=3 => String::new(),
        4 => "fn bad_block() { import package::illegal::inside; }\n".to_owned(),
        5 => "import package::broken::;\n".to_owned(),
        6 => "@if(FEAT_A >= 2)\nfn bad_cmp() {}\n".to_owned(),
        _ => "@if(GAIN)\nfn bad_decl_ref() {}\n".to_owned(),
    };

    let origin = spec.origin.as_prefix();
    let root = format!(
        "/*! ---\nname: fuzz_wesl\ndescription: autarkie wesl\ntypes:\n  - Scalar = enum(f32, f16)\nparams:\n  - GAIN = u32 := 2\ntest-matrix:\n  - {{ Scalar: f16, GAIN: 2 }}\n--- */\nimport {origin}core::{{alpha, beta as b}};\n{vis}struct FixedUniform {{ x: f32, y: u32 }}\n{cond_struct}//!include \"frag\" with Scalar = Scalar\n{anomaly}{entry}"
    );
    (frag, root)
}

#[cfg(test)]
mod tests {
    use super::run_wesl_tmpl_grammar_fuzz;

    #[test]
    fn test_wesl_tmpl_nautilus_and_autarkie_fuzz_smoke() -> Result<(), libafl::Error> {
        let report = run_wesl_tmpl_grammar_fuzz(0xCAFE_5745_534C, 48)?;
        assert!(report.valid_modules_verified > 0);
        assert!(report.adversarial_modules_rejected > 0);
        Ok(())
    }
}
