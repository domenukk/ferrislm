//! Structural validation of a shader source, without expanding it.
//!
//! Expansion needs runtime arguments — a workgroup size is chosen against queried device
//! limits — so a build script cannot run it. Everything *structural* is knowable without
//! them: whether the frontmatter is well formed and complete, whether every declaration
//! is used, whether directives are spelled correctly and balance, whether a `//!match`
//! covers its domain, whether an `//!include` names a file that exists, and whether the
//! body respects the rule that declared parameters are native identifiers.
//!
//! Unlike expansion, both sides of every conditional and every `//!case` arm are
//! inspected: a flag that happens to be off today must not hide a broken `//!include`
//! from the build. Conditions are type-checked by evaluating them against each
//! declared type's [`crate::ScalarType::witness`], which is exact because no condition
//! error depends on a parameter's value.
//!
//! The walk itself — directive parsing, block balance, `//!match` exhaustiveness, the
//! redeclaration and unused checks — is [`crate::walk`], shared with expansion.

use std::collections::BTreeMap;

use crate::{
    condition::{Bindings, Condition, Resolution, is_branch_satisfiable},
    dialect::{PushConstantSlot, find_webgpu_push_slot_collision_line},
    error::{Error, ErrorKind, Result},
    header::{
        Header, SourceLanguage, SourceName, classify_source_name, include_stem,
        module_satisfies_requirement, source_language,
    },
    include_binding::check_include_bindings,
    param::{ScalarValue, WgslType},
    placeholder::{self, render_names},
    walk::{Site, Visitor, walk},
    wesl::WeslValidationMode,
};

/// The units an `//!include` may name, keyed by stem, each with its parsed header and optional source.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KnownFragments {
    /// Parsed headers by stem.
    headers: BTreeMap<String, Header>,
    /// Optional raw fragment sources by stem (for build-time `requires:` contract verification).
    sources: BTreeMap<String, String>,
}

impl KnownFragments {
    /// Nothing registered: every `//!include` is unknown.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Parses the header of every `(name, source)` pair and registers it under the stem
    /// of `name`.
    ///
    /// # Errors
    ///
    /// Returns the first header that fails to parse, attributed to its `name`.
    pub fn parse<N, S>(sources: impl IntoIterator<Item = (N, S)>) -> Result<Self>
    where
        N: AsRef<str>,
        S: AsRef<str>,
    {
        let mut known = Self::new();
        let mut pending: Vec<(N, S)> = sources.into_iter().collect();
        while !pending.is_empty() {
            let mut deferred = Vec::new();
            let mut first_err: Option<Error> = None;
            let mut progressed = false;
            for (name, source) in pending {
                match Header::parse_with_known(name.as_ref(), source.as_ref(), &known.headers) {
                    Ok(header) => {
                        known.insert_with_source(name.as_ref(), header, source.as_ref());
                        progressed = true;
                    }
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                        deferred.push((name, source));
                    }
                }
            }
            if !progressed {
                if let Some(err) = first_err {
                    return Err(err);
                }
                break;
            }
            pending = deferred;
        }
        Ok(known)
    }

    /// Registers an already parsed `header` under the stem of `name`, replacing an
    /// earlier entry for that stem.
    pub fn insert(&mut self, name: &str, header: Header) {
        self.headers.insert(include_stem(name).to_owned(), header);
    }

    /// Registers an already parsed `header` and its raw source text under the stem of `name`.
    pub fn insert_with_source(&mut self, name: &str, header: Header, source: &str) {
        let stem = include_stem(name).to_owned();
        self.headers.insert(stem.clone(), header);
        self.sources.insert(stem, source.to_owned());
    }

    /// The header registered under the stem of `name`, if any.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Header> {
        self.headers.get(include_stem(name))
    }

    /// Every registered stem, in sorted order.
    #[must_use = "iterators are lazy and do nothing unless consumed"]
    pub fn stems(&self) -> impl Iterator<Item = &str> {
        self.headers.keys().map(String::as_str)
    }

    /// Borrows the underlying stem-to-header map for cross-template header resolution and expansion.
    #[must_use]
    pub(crate) const fn headers(&self) -> &BTreeMap<String, Header> {
        &self.headers
    }

    /// Computes all fragment stems transitively reachable via `//!include` from `root_source`.
    pub(crate) fn reachable_stems(
        &self,
        root_source: &str,
        root_end_line: usize,
    ) -> std::collections::BTreeSet<String> {
        let mut visited = std::collections::BTreeSet::new();
        let mut stack = crate::key::extract_direct_includes_from_body(root_source, root_end_line);
        while let Some(stem) = stack.pop() {
            if !visited.insert(stem.clone()) {
                continue;
            }
            if let Some(frag_src) = self.sources.get(&stem) {
                let body_start = self.headers.get(&stem).map_or_else(
                    || crate::header::frontmatter_end_line(frag_src),
                    |h| h.end_line,
                );
                for next in crate::key::extract_direct_includes_from_body(frag_src, body_start) {
                    if !visited.contains(&next) {
                        stack.push(next);
                    }
                }
            }
        }
        visited
    }

    /// Returns `(header, source)` pairs for fragments transitively included by `root_source`
    /// except `excluded_stem`.
    fn reachable_extra_units(
        &self,
        root_source: &str,
        root_end_line: usize,
        excluded_stem: &str,
    ) -> Vec<(&Header, &str)> {
        let reachable = self.reachable_stems(root_source, root_end_line);
        reachable
            .iter()
            .filter(|stem| stem.as_str() != excluded_stem)
            .filter_map(|stem| {
                let hdr = self.headers.get(stem)?;
                let src = self.sources.get(stem).map_or("", String::as_str);
                Some((hdr, src))
            })
            .collect()
    }
}

/// Checks `source` for every error that does not depend on runtime arguments.
///
/// # Errors
///
/// Returns an [`Error`] for any frontmatter, directive, include-binding, include-contract,
/// unreachable-branch, unused-declaration, or WebGPU push-constant slot-collision defect.
pub fn validate_source(unit: &str, source: &str, known: &KnownFragments) -> Result<()> {
    let header = Header::parse_with_known(unit, source, &known.headers)?;
    validate_parsed_source(unit, source, &header, known)
}

/// Validates `source` against an already-parsed `header`, avoiding a redundant header
/// parse in callers such as [`crate::build_support`].
pub(crate) fn validate_parsed_source(
    unit: &str,
    source: &str,
    header: &Header,
    known: &KnownFragments,
) -> Result<()> {
    let lang = check_metadata(unit, header)?;
    let wesl_mode = match lang {
        SourceLanguage::Wgsl | SourceLanguage::Wesl => WeslValidationMode::FullWgslOrWesl,
        SourceLanguage::Msl | SourceLanguage::Glsl => WeslValidationMode::RejectImportsInNonWgsl,
    };
    walk(
        unit,
        source,
        header,
        wesl_mode,
        &mut Structural {
            header,
            source,
            known,
        },
    )?;
    let reachable = known.reachable_stems(source, header.end_line);
    let all_reachable_sources_available = reachable
        .iter()
        .all(|stem| known.sources.contains_key(stem));
    if all_reachable_sources_available
        && header
            .types
            .values()
            .any(crate::param::TypeParam::has_struct_variants)
    {
        let mut unit_sources: Vec<&str> = Vec::with_capacity(reachable.len().saturating_add(1));
        unit_sources.push(source);
        for stem in &reachable {
            if let Some(frag_src) = known.sources.get(stem) {
                unit_sources.push(frag_src.as_str());
            }
        }
        for tp in header.types.values() {
            for st_name in &tp.struct_variants {
                if st_name == &tp.name {
                    return Err(Error::new(
                        unit,
                        tp.line,
                        ErrorKind::InvalidHeaderSyntax {
                            message: format!(
                                "type parameter `{}` cannot include self-referential `struct {st_name}` in its domain",
                                tp.name
                            ),
                        },
                    ));
                }
                if !crate::build_support::module_declares_type_name(st_name, &unit_sources) {
                    return Err(Error::new(
                        unit,
                        tp.line,
                        ErrorKind::UnknownDomainType {
                            name: tp.name.clone(),
                            token: format!("struct {st_name} (not declared or imported in module)"),
                        },
                    ));
                }
            }
        }
    }
    if matches!(lang, SourceLanguage::Wgsl | SourceLanguage::Wesl) {
        let slot = header
            .webgpu_push_slot
            .unwrap_or(PushConstantSlot::DEFAULT_WEBGPU);
        if let Some(collision_line) = find_webgpu_push_slot_collision_line(source, slot) {
            return Err(Error::new(
                unit,
                collision_line,
                ErrorKind::PushConstantSlotCollision {
                    group: slot.group,
                    binding: slot.binding,
                },
            ));
        }
        if !reachable.is_empty() {
            let mut combined = String::from(source);
            for stem in &reachable {
                if let Some(frag_src) = known.sources.get(stem) {
                    combined.push('\n');
                    combined.push_str(frag_src);
                }
            }
            if find_webgpu_push_slot_collision_line(&combined, slot).is_some() {
                let root_lines = source.lines().count().max(1);
                return Err(Error::new(
                    unit,
                    header.end_line.max(1).min(root_lines),
                    ErrorKind::PushConstantSlotCollision {
                        group: slot.group,
                        binding: slot.binding,
                    },
                ));
            }
        }
    }
    Ok(())
}

/// Requires a unit to be a `.tmpl.{wgsl,metal,glsl}` carrying metadata whose `name:` is its stem.
fn check_metadata(unit: &str, header: &Header) -> Result<SourceLanguage> {
    let Some(lang) = source_language(unit) else {
        return Err(Error::new(unit, 1, ErrorKind::NotATemplate));
    };
    let Some(metadata) = header.metadata.as_ref() else {
        return Err(Error::new(unit, 1, ErrorKind::MissingHeader));
    };
    let expected = include_stem(unit);
    if metadata.name == expected {
        Ok(lang)
    } else {
        Err(Error::new(
            unit,
            1,
            ErrorKind::NameMismatch {
                declared: metadata.name.clone(),
                expected: expected.to_owned(),
            },
        ))
    }
}

/// A parsed header is what an `//!if` is type-checked against before any argument is bound.
impl Bindings for Header {
    fn resolve(&self, name: &str) -> Resolution {
        if self.types.contains_key(name) || self.enums.contains_key(name) {
            return Resolution::TypeParam;
        }
        if let Some(vp) = self.params.get(name) {
            if vp.constraint.is_symbolic() {
                return Resolution::TypeParam;
            }
            return Resolution::Value(vp.ty.witness());
        }
        if let Some(c) = self.consts.get(name) {
            if c.constraint.is_symbolic() {
                return Resolution::TypeParam;
            }
            return Resolution::Value(c.value);
        }
        Resolution::classify_with_override(None, false, self.overrides.contains_key(name))
    }

    fn eval_match(&self, param: &str, variants: &[&str]) -> core::result::Result<bool, ErrorKind> {
        crate::condition::eval_match_against_header(
            self,
            param,
            variants,
            crate::condition::MatchSubject::Unbound,
        )
    }

    fn value_names(&self) -> impl Iterator<Item = &str> {
        self.consts
            .iter()
            .filter_map(|(k, c)| (!c.constraint.is_symbolic()).then_some(k.as_str()))
            .chain(
                self.params
                    .iter()
                    .filter_map(|(k, p)| (!p.constraint.is_symbolic()).then_some(k.as_str())),
            )
    }
}

/// Validation's side of the body walk: no scope, no output, every arm inspected.
struct Structural<'v> {
    header: &'v Header,
    source: &'v str,
    known: &'v KnownFragments,
}

impl<'u> Visitor<'u> for Structural<'_> {
    fn condition(&mut self, at: Site<'_>, condition: &Condition<'u>) -> Result<bool> {
        condition
            .check(self.header)
            .map_err(|kind| at.error(kind))?;
        Ok(true)
    }

    fn check_branch_reachability(
        &mut self,
        at: Site<'_>,
        must_true: &[&Condition<'u>],
        must_false: &[&Condition<'u>],
        branch_desc: &str,
    ) -> Result<()> {
        if is_branch_satisfiable(self.header, must_true, must_false) == Some(false) {
            return Err(at.error(ErrorKind::UnreachableBranch {
                branch: branch_desc.to_owned(),
            }));
        }
        Ok(())
    }

    fn bound_type(&self, _param: &str) -> Option<WgslType> {
        None
    }

    fn bound_value(&self, _param: &str) -> Option<ScalarValue> {
        None
    }

    fn source_line(&mut self, _line: &'u str, _emitting: bool) {}

    fn panic(&mut self, at: Site<'_>, message: &'u str, _emitting: bool) -> Result<()> {
        let declared: BTreeMap<String, String> = self
            .header
            .declared_names()
            .into_iter()
            .filter(|name| !self.header.enums.contains_key(*name))
            .map(|name| (name.to_owned(), String::new()))
            .collect();
        placeholder::interpolate(at.unit, at.line, message, &declared).map(drop)
    }

    fn assert_invariant(
        &mut self,
        at: Site<'_>,
        condition: &Condition<'u>,
        message: &'u str,
        _emitting: bool,
    ) -> Result<()> {
        condition
            .check(self.header)
            .map_err(|kind| at.error(kind))?;
        let declared: BTreeMap<String, String> = self
            .header
            .declared_names()
            .into_iter()
            .filter(|name| !self.header.enums.contains_key(*name))
            .map(|name| (name.to_owned(), String::new()))
            .collect();
        placeholder::interpolate(at.unit, at.line, message, &declared).map(drop)
    }

    fn include(
        &mut self,
        at: Site<'_>,
        target: &'u str,
        bindings: &[(&'u str, &'u str)],
        _emitting: bool,
    ) -> Result<()> {
        if matches!(classify_source_name(target), SourceName::NotATemplate) {
            return Err(at.error(ErrorKind::NotATemplate));
        }
        let Some(fragment) = self.known.get(target) else {
            return Err(at.error(ErrorKind::UnknownInclude {
                name: target.to_owned(),
                available: render_names(self.known.stems()),
            }));
        };
        check_include_bindings(at, target, self.header, fragment, bindings)?;
        if !fragment.requires.is_empty() {
            let frag_stem = include_stem(target);
            let extra_units =
                self.known
                    .reachable_extra_units(self.source, self.header.end_line, frag_stem);
            for req in &fragment.requires {
                if !module_satisfies_requirement(self.header, self.source, &extra_units, req) {
                    return Err(at.error(ErrorKind::UnsatisfiedIncludeContract {
                        include: target.to_owned(),
                        requirement: req.describe(),
                    }));
                }
            }
        }
        Ok(())
    }

    fn include_requires(&self, target: &str) -> &[crate::header::IncludeRequirement] {
        self.known
            .get(target)
            .map_or(&[], |frag| frag.requires.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::{KnownFragments, validate_source};
    use crate::error::ErrorKind;

    const UNIT: &str = "scale.tmpl.wgsl";

    /// The fragment `valid_source` includes: one required type parameter, one optional
    /// value parameter, and a body that uses both.
    const COMMON: &str = "\
/*! ---
name: common
description: Shared helpers
types:
  - Scalar = enum(f32, f16)
params:
  - WITH_RMS = bool := false
--- */
fn half(x: Scalar) -> Scalar {
//!if WITH_RMS
    return x * Scalar(0.25);
//!else
    return x * Scalar(0.5);
//!endif
}
";

    fn known() -> KnownFragments {
        KnownFragments::parse([("include/common.tmpl.wgsl", COMMON)])
            .expect("the fixture fragment must parse")
    }

    fn valid_source() -> String {
        "\
/*! ---
name: scale
description: Scales a buffer
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - WITH_MASK = bool := false
--- */
//!include \"./include/common.tmpl.wgsl\" with Scalar = Scalar
//!match Scalar
//!case f32
const EPSILON: Scalar = 1e-6;
//!case f16
const EPSILON: Scalar = 1e-3;
//!endmatch
//!if !WITH_MASK
@compute @workgroup_size(WORKGROUP_SIZE)
fn main() {}
//!endif
"
        .to_owned()
    }

    fn check(source: &str) -> Result<(), ErrorKind> {
        validate_source(UNIT, source, &known()).map_err(|err| err.kind().clone())
    }

    /// Swaps the fixture's `//!include` line for `line`.
    fn with_include(line: &str) -> String {
        valid_source().replace(
            "//!include \"./include/common.tmpl.wgsl\" with Scalar = Scalar",
            line,
        )
    }

    #[test]
    fn checks_include_bindings_against_the_fragment_header() {
        check(&with_include("//!include \"common\" with Scalar = f16")).unwrap();
        check(&with_include(
            "//!include \"common\" with Scalar = Scalar, WITH_RMS = WITH_MASK",
        ))
        .unwrap();
        check(&with_include(
            "//!include \"common\" with Scalar = Scalar, WITH_RMS = true",
        ))
        .unwrap();

        assert!(matches!(
            check(&with_include("//!include \"common\" with Scalar = Scalar, X = 1")).unwrap_err(),
            ErrorKind::UndeclaredIncludeBinding { include, param, .. }
                if include == "common" && param == "X"
        ));
        assert!(matches!(
            check(&with_include("//!include \"common\" with Scalar = Elem")).unwrap_err(),
            ErrorKind::UnresolvableIncludeBinding { param, value, .. }
                if param == "Scalar" && value == "Elem"
        ));
        assert!(matches!(
            check(&with_include("//!include \"common\"")).unwrap_err(),
            ErrorKind::MissingBinding { name, .. } if name == "Scalar"
        ));
        assert!(matches!(
            check(&with_include(
                "//!include \"common\" with Scalar = Scalar, WITH_RMS = 1"
            ))
            .unwrap_err(),
            ErrorKind::IncludeBindingMismatch { param, expected, found, .. }
                if param == "WITH_RMS" && expected == "bool" && found == "the u32 literal `1`"
        ));
        assert!(matches!(
            check(&with_include(
                "//!include \"common\" with Scalar = Scalar, WITH_RMS = WORKGROUP_SIZE"
            ))
            .unwrap_err(),
            ErrorKind::IncludeBindingMismatch { param, found, .. }
                if param == "WITH_RMS" && found == "`WORKGROUP_SIZE`, a u32 value parameter"
        ));
        assert!(matches!(
            check(&with_include("//!include \"common\" with Scalar = u32")).unwrap_err(),
            ErrorKind::TypeNotInDomain { name, actual, .. } if name == "Scalar" && actual == "u32"
        ));
    }

    #[test]
    fn rejects_forwarding_a_type_parameter_into_a_narrower_domain() {
        let wide = valid_source().replace(
            "  - Scalar = enum(f32, f16)\n",
            "  - Scalar = enum(f32, f16, i32)\n",
        );
        let err = validate_source(UNIT, &wide, &known()).unwrap_err();
        assert_eq!(err.line(), 10);
        assert!(matches!(
            err.kind(),
            ErrorKind::IncludeBindingMismatch { include, param, expected, found }
                if include == "./include/common.tmpl.wgsl"
                    && param == "Scalar"
                    && expected == "enum(f32, f16)"
                    && found == "`Scalar`, a type parameter over enum(f32, f16, i32)"
        ));
    }

    #[test]
    fn attributes_a_missing_required_binding_to_the_include_line() {
        let err =
            validate_source(UNIT, &with_include("//!include \"common\""), &known()).unwrap_err();
        assert_eq!((err.unit(), err.line()), (UNIT, 10));
        assert!(matches!(
            err.kind(),
            ErrorKind::MissingBinding { name, expected } if name == "Scalar" && expected == "enum(f32, f16)"
        ));
    }

    #[test]
    fn accepts_a_well_formed_template() {
        check(&valid_source()).unwrap();
    }

    #[test]
    fn requires_metadata_that_matches_the_file() {
        assert!(matches!(
            check("fn main() {}").unwrap_err(),
            ErrorKind::MissingHeader
        ));
        assert!(matches!(
            check(&valid_source().replace("name: scale", "name: scaled")).unwrap_err(),
            ErrorKind::NameMismatch { declared, .. } if declared == "scaled"
        ));
    }

    #[test]
    fn type_checks_conditions_before_any_argument_is_bound() {
        let conditional = |condition: &str| {
            format!(
                "\
/*! ---
name: scale
description: Scales a buffer
params:
  - WORKGROUP_SIZE = u32
  - WITH_MASK = bool := false
--- */
const MASK_ENABLED: bool = WITH_MASK;
//!if {condition}
@compute @workgroup_size(WORKGROUP_SIZE)
fn main() {{}}
//!endif
"
            )
        };

        check(&conditional("WITH_MASK")).unwrap();
        check(&conditional("!WITH_MASK")).unwrap();
        check(&conditional("WORKGROUP_SIZE")).unwrap();
        check(&conditional("WORKGROUP_SIZE >= 64 && !WITH_MASK")).unwrap();
        check(&conditional(
            "(WORKGROUP_SIZE == 32 || WORKGROUP_SIZE == 64) != WITH_MASK",
        ))
        .unwrap();
        assert!(matches!(
            check(&conditional("NOPE")).unwrap_err(),
            ErrorKind::UndeclaredConditionParam { name, .. } if name == "NOPE"
        ));
        assert!(matches!(
            check(&conditional("WORKGROUP_SIZE == WITH_MASK")).unwrap_err(),
            ErrorKind::ConditionTypeMismatch { .. }
        ));
        assert!(matches!(
            check(&conditional("WORKGROUP_SIZE == -1")).unwrap_err(),
            ErrorKind::ConditionLiteralMismatch { literal, .. } if literal == "-1"
        ));
        assert!(matches!(
            check(&conditional("WITH_MASK < WORKGROUP_SIZE")).unwrap_err(),
            ErrorKind::ConditionTypeMismatch { .. }
        ));
        assert!(matches!(
            check(&conditional("WITH_MASK <= WITH_MASK")).unwrap_err(),
            ErrorKind::BoolOrdering { .. }
        ));
        assert!(matches!(
            check(&conditional("1")).unwrap_err(),
            ErrorKind::ConstantCondition { .. }
        ));
        assert!(matches!(
            check(&conditional("WORKGROUP_SIZE >")).unwrap_err(),
            ErrorKind::ConditionSyntax { .. }
        ));
    }

    #[test]
    fn rejects_a_match_that_does_not_cover_its_domain() {
        let truncated = valid_source().replace("//!case f16\nconst EPSILON: Scalar = 1e-3;\n", "");
        assert!(matches!(
            check(&truncated).unwrap_err(),
            ErrorKind::NonExhaustiveMatch { param, .. } if param == "Scalar"
        ));
        assert!(matches!(
            check(&valid_source().replace("//!case f16", "//!case f64")).unwrap_err(),
            ErrorKind::UnknownMatchVariant { variant, .. } if variant == "f64"
        ));
        assert!(matches!(
            check(&valid_source().replace("//!match Scalar", "//!match WORKGROUP_SIZE"))
                .unwrap_err(),
            ErrorKind::UndeclaredTypeParam { .. }
        ));
    }

    #[test]
    fn rejects_placeholders_and_shadowed_declarations() {
        assert!(matches!(
            check(&valid_source().replace(
                "@workgroup_size(WORKGROUP_SIZE)",
                "@workgroup_size({{WORKGROUP_SIZE}})"
            ))
            .unwrap_err(),
            ErrorKind::PlaceholderOutsidePanic { .. }
        ));
        assert!(matches!(
            check(&valid_source().replace("fn main() {}", "const WORKGROUP_SIZE: u32 = 64u;\nfn main() {}")).unwrap_err(),
            ErrorKind::RedeclaredParam { name, .. } if name == "WORKGROUP_SIZE"
        ));
    }

    #[test]
    fn checks_inside_branches_that_expansion_would_skip() {
        let hidden =
            valid_source().replace("//!endif", "//!else\n//!include \"missing\"\n//!endif");
        assert!(matches!(
            check(&hidden).unwrap_err(),
            ErrorKind::UnknownInclude { name, .. } if name == "missing"
        ));
    }

    #[test]
    fn rejects_include_inside_function_or_struct_block() {
        let inside_fn = valid_source().replace(
            "fn main() {}",
            "fn main() {\n//!include \"common\" with Scalar = Scalar\n}",
        );
        assert!(matches!(
            check(&inside_fn).unwrap_err(),
            ErrorKind::IncludeInsideBlock { target } if target == "common"
        ));
    }

    #[test]
    fn rejects_removed_unused_directive_as_unknown() {
        let removed = valid_source().replace("//!match Scalar", "//!unused: GONE\n//!match Scalar");
        assert!(matches!(
            check(&removed).unwrap_err(),
            ErrorKind::UnknownDirective { directive } if directive == "unused: GONE"
        ));
    }

    #[test]
    fn block_comment_mentions_never_satisfy_the_unused_check() {
        let commented_out = valid_source().replace(
            "@compute @workgroup_size(WORKGROUP_SIZE)\nfn main() {}",
            "/* outer /* inner */ WORKGROUP_SIZE */\nfn main() {}",
        );
        assert!(matches!(
            check(&commented_out).unwrap_err(),
            ErrorKind::UnusedParam { name } if name == "WORKGROUP_SIZE"
        ));
    }

    #[test]
    fn rejects_structural_damage() {
        let source = valid_source();
        let damaged = |from: &str, to: &str| check(&source.replacen(from, to, 1)).unwrap_err();
        assert!(matches!(
            damaged("//!endif", ""),
            ErrorKind::UnterminatedConditional { count: 1 }
        ));
        assert!(matches!(
            damaged("//!if !WITH_MASK", ""),
            ErrorKind::DanglingEndif
        ));
        assert!(matches!(
            damaged("//!endmatch", ""),
            ErrorKind::UnterminatedMatch
        ));
        assert!(matches!(
            damaged("//!case f32", "//!frobnicate"),
            ErrorKind::UnknownDirective { directive } if directive == "frobnicate"
        ));
    }
}
