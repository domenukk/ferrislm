//! The `/*! --- ... --- */` frontmatter block: the declaration surface of a template.
//!
//! ```wgsl
//! /*! ---
//! name: argmax
//! description: Greedy token selection kernel with an optional mask buffer
//! types:
//!   - Scalar = enum(f32, f16)
//! params:
//!   - WORKGROUP_SIZE = u32 enum(64, 128, 256)
//!   - WITH_MASK = bool := false
//! overrides:
//!   - @id(0) FAST_PATH = bool := true
//! --- */
//! ```

mod const_eval;
mod contracts;
mod domains;
mod items;
mod matrix;
mod reload;
mod unreferenced;

use std::collections::{BTreeMap, BTreeSet};

pub use contracts::{IncludeRequirement, RequiredItemKind, RequiredVarKind};
pub(crate) use contracts::{module_satisfies_requirement, source_satisfies_requirement};
pub(crate) use unreferenced::Unreferenced;

use crate::{
    dialect::PushConstantSlot,
    error::{Error, ErrorKind, Result},
    names::{Case, is_identifier_char},
    param::{
        ConstParam, OverrideParam, ScalarValue, SymbolicEnum, TypeParam, ValueConstraint,
        ValueParam, WgslType, symbolic_variant_const_name,
    },
    synth,
};

/// Extension marking a WGSL shader template.
pub const TMPL_WGSL_EXTENSION: &str = ".tmpl.wgsl";

/// Extension marking a WESL (WebGPU Extended Shading Language) shader template.
pub const TMPL_WESL_EXTENSION: &str = ".tmpl.wesl";

/// Extension marking a Metal Shading Language (MSL) shader template.
pub const TMPL_METAL_EXTENSION: &str = ".tmpl.metal";

/// Extension marking a GLSL shader template.
pub const TMPL_GLSL_EXTENSION: &str = ".tmpl.glsl";

/// Extension of a bare WGSL file, which is never a valid shader source.
pub const PLAIN_WGSL_EXTENSION: &str = ".wgsl";

/// Extension of a bare WESL file, rejected in template-swept directories.
pub const PLAIN_WESL_EXTENSION: &str = ".wesl";

/// Extension of a bare MSL file, rejected in template-swept directories.
pub const PLAIN_METAL_EXTENSION: &str = ".metal";

/// Extension of a bare GLSL file, rejected in template-swept directories.
pub const PLAIN_GLSL_EXTENSION: &str = ".glsl";

/// Source shading language implied by a template file extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SourceLanguage {
    /// `.tmpl.wgsl` — portable WGSL lowered for `Vulkan`, `WebGpu`, or `Wesl`.
    Wgsl,
    /// `.tmpl.wesl` — WebGPU Extended Shading Language lowered for `Wesl` by default.
    Wesl,
    /// `.tmpl.metal` — Metal Shading Language lowered for `Msl`.
    Msl,
    /// `.tmpl.glsl` — GLSL 460 (`VK_KHR_cooperative_matrix`, etc.) lowered for `Glsl`.
    Glsl,
}

impl SourceLanguage {
    /// Returns the file extension for this template source language.
    #[must_use]
    pub const fn template_extension(self) -> &'static str {
        match self {
            Self::Wgsl => TMPL_WGSL_EXTENSION,
            Self::Wesl => TMPL_WESL_EXTENSION,
            Self::Msl => TMPL_METAL_EXTENSION,
            Self::Glsl => TMPL_GLSL_EXTENSION,
        }
    }

    /// Returns the default [`crate::TargetDialect`] for expanding a template in this language.
    #[must_use]
    pub const fn default_dialect(self) -> crate::TargetDialect {
        match self {
            Self::Wgsl => crate::TargetDialect::Vulkan,
            Self::Wesl => crate::TargetDialect::Wesl,
            Self::Msl => crate::TargetDialect::Msl,
            Self::Glsl => crate::TargetDialect::Glsl,
        }
    }
}

/// Returns the [`SourceLanguage`] for a template file name (`.tmpl.wgsl`, `.tmpl.wesl`, `.tmpl.metal`, `.tmpl.glsl`).
#[must_use]
pub fn source_language(file_name: &str) -> Option<SourceLanguage> {
    if file_name.ends_with(TMPL_WGSL_EXTENSION) {
        Some(SourceLanguage::Wgsl)
    } else if file_name.ends_with(TMPL_WESL_EXTENSION) {
        Some(SourceLanguage::Wesl)
    } else if file_name.ends_with(TMPL_METAL_EXTENSION) {
        Some(SourceLanguage::Msl)
    } else if file_name.ends_with(TMPL_GLSL_EXTENSION) {
        Some(SourceLanguage::Glsl)
    } else {
        None
    }
}

/// What a file name in a shader tree denotes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SourceName<'a> {
    /// A `.tmpl.wgsl`, `.tmpl.wesl`, `.tmpl.metal`, or `.tmpl.glsl` shader template, carrying its stem.
    Template(&'a str),
    /// A bare `.wgsl`, `.wesl`, `.metal`, or `.glsl` file: a shader by extension, not a template.
    NotATemplate,
    /// Not a shader file at all (e.g. `README.md`); ignored during sweeps.
    Ignored,
}

/// Classifies `file_name` as a shader template, a misnamed bare shader, or an unrelated file.
#[must_use]
pub fn classify_source_name(file_name: &str) -> SourceName<'_> {
    if let Some(stem) = file_name
        .strip_suffix(TMPL_WGSL_EXTENSION)
        .or_else(|| file_name.strip_suffix(TMPL_WESL_EXTENSION))
        .or_else(|| file_name.strip_suffix(TMPL_METAL_EXTENSION))
        .or_else(|| file_name.strip_suffix(TMPL_GLSL_EXTENSION))
    {
        SourceName::Template(stem)
    } else if file_name.ends_with(PLAIN_WGSL_EXTENSION)
        || file_name.ends_with(PLAIN_WESL_EXTENSION)
        || file_name.ends_with(PLAIN_METAL_EXTENSION)
        || file_name.ends_with(PLAIN_GLSL_EXTENSION)
    {
        SourceName::NotATemplate
    } else {
        SourceName::Ignored
    }
}

/// Opens the frontmatter block. Chosen so the block is also a valid WGSL/MSL/GLSL comment.
const HEADER_OPEN: &str = "/*! ---";

/// Closes the frontmatter block.
const HEADER_CLOSE: &str = "--- */";

/// Frontmatter key holding the template's name, which must equal its file stem.
const SECTION_NAME: &str = "name";

/// Frontmatter key holding the one-line description of what the template does.
const SECTION_DESCRIPTION: &str = "description";

/// Frontmatter key overriding the WebGPU push-constant `@group(G) @binding(B)` slot.
const SECTION_WEBGPU_PUSH_SLOT: &str = "webgpu-push-slot";

/// Frontmatter key enforcing that `test-matrix:` includes a portable baseline fallback (`required` | `optional`).
const SECTION_FALLBACK: &str = "fallback";

/// Frontmatter section declaring GPU type parameters (`alias`) and reusable symbolic unit enums.
const SECTION_TYPES: &str = "types";

/// Frontmatter section declaring immutable author-fixed constants (`const`, not on `Params`).
const SECTION_CONSTS: &str = "consts";

/// Frontmatter section declaring caller-supplied value parameters, lowered to WGSL `const` declarations.
const SECTION_PARAMS: &str = "params";

/// Frontmatter section declaring pipeline-overridable constants (`@id(N) override`).
const SECTION_OVERRIDES: &str = "overrides";

/// Frontmatter section declaring typed interface requirements for `//!include` fragments.
const SECTION_REQUIRES: &str = "requires";

/// Frontmatter section declaring fallback values used only when expanding `test-matrix:` points.
const SECTION_TEST_DEFAULTS: &str = "test-defaults";

/// Frontmatter section declaring test matrix parameter combinations for host validation.
const SECTION_TEST_MATRIX: &str = "test-matrix";

/// Every section the language defines.
const SECTIONS: &[&str] = &[
    SECTION_NAME,
    SECTION_DESCRIPTION,
    SECTION_WEBGPU_PUSH_SLOT,
    SECTION_FALLBACK,
    SECTION_TYPES,
    SECTION_CONSTS,
    SECTION_PARAMS,
    SECTION_OVERRIDES,
    SECTION_REQUIRES,
    SECTION_TEST_DEFAULTS,
    SECTION_TEST_MATRIX,
];

/// Separates a section key from its inline value.
pub(super) const KEY_SEPARATOR: char = ':';

/// Marks a list item inside a frontmatter list section.
pub(super) const ITEM_BULLET: &str = "- ";

/// Separates a declaration's name from its type annotation.
pub(super) const TYPE_SEPARATOR: char = '=';

/// Separates a declaration's type annotation from its default value.
pub(super) const DEFAULT_SEPARATOR: &str = ":=";

/// Separates variants inside a domain, and names inside a diagnostic list.
pub(super) const LIST_SEPARATOR: &str = ",";

/// Joins names when a list is rendered into a diagnostic.
pub(super) const DIAGNOSTIC_SEPARATOR: &str = ", ";

/// Optional double quoting around a metadata value, stripped if present.
pub(super) const DOUBLE_QUOTE: char = '"';

/// Optional single quoting around a metadata value, stripped if present.
pub(super) const SINGLE_QUOTE: char = '\'';

/// Path separator in an `//!include` target, normalized away to build a lookup key.
const PATH_SEPARATOR: char = '/';

/// Leading `./` on a relative `//!include` target, stripped to build a lookup key.
const RELATIVE_PREFIX: &str = "./";

/// The mandatory metadata of a template: what it is called and what it does.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Metadata {
    /// The template's name, which must equal its file stem.
    pub name: String,
    /// One line describing what the template computes.
    pub description: String,
}

/// One parameter combination in a template's `test-matrix:` frontmatter section.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TestPoint {
    /// Bound built-in type parameters (`Scalar -> WgslType::F16`), including defaulted ones.
    pub types: BTreeMap<String, WgslType>,
    /// Bound user-defined struct type parameters (`Payload -> "PackedTile"`), including defaulted ones.
    pub struct_types: BTreeMap<String, String>,
    /// Bound symbolic unit-enum variant names (`BLEND -> "Multiply"`), including defaulted ones.
    pub enums: BTreeMap<String, String>,
    /// Bound value parameters (`WORKGROUP_SIZE -> ScalarValue::U32(64)`), including defaulted ones.
    pub params: BTreeMap<String, ScalarValue>,
    /// One-based line number of the `- { ... }` entry.
    pub line: usize,
}

/// A parsed `/*! --- ... --- */` frontmatter block.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Header {
    /// `name:` and `description:`, present iff a frontmatter block was found.
    pub metadata: Option<Metadata>,
    /// Type parameters, lowered to `alias Name = f16;` or `alias Name = StructType;`.
    pub types: BTreeMap<String, TypeParam>,
    /// Reusable symbolic unit enum definitions declared under `types:` (`- Mode = enum(A, B)`).
    pub enums: BTreeMap<String, SymbolicEnum>,
    /// Immutable author-fixed constants declared under `consts:` (`- MAX = u32 := 4`).
    pub consts: BTreeMap<String, ConstParam>,
    /// Value parameters, lowered to `const NAME: u32 = 256u;`.
    pub params: BTreeMap<String, ValueParam>,
    /// Pipeline specialization overrides, lowered to `@id(N) override NAME: T = D;`.
    pub overrides: BTreeMap<String, OverrideParam>,
    /// Typed interface contract items declared by an `//!include` fragment (`requires:`).
    pub requires: Vec<IncludeRequirement>,
    /// Explicit WebGPU uniform push-constant slot override (`webgpu-push-slot:`), if declared.
    pub webgpu_push_slot: Option<PushConstantSlot>,
    /// When `true` (`fallback: required`), build-time validation enforces that at least one
    /// `test-matrix:` point requires zero optional GPU features ([`crate::DeviceFeatures::WEBGPU_BASELINE`]).
    pub require_portable_fallback: bool,
    /// Validated `test-matrix:` entries for host shader validation.
    pub test_matrix: Vec<TestPoint>,
    /// One-based line of the closing `--- */`, or `0` when there is no block.
    pub end_line: usize,
    /// Local `consts:` names referenced inside frontmatter defaults or `test-matrix:` entries.
    pub(crate) frontmatter_used_consts: BTreeSet<String>,
}

/// Tracks which section subsequent item lines belong to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Section {
    /// Items declare GPU type parameters or reusable symbolic unit enums.
    Types,
    /// Items declare immutable compile-time constants (`- NAME = TYPE := VALUE`).
    Consts,
    /// Items declare caller-supplied value parameters.
    Params,
    /// Items declare pipeline specialization overrides.
    Overrides,
    /// Items declare fragment interface requirements.
    Requires,
    /// Items declare `- NAME = VALUE` defaults used only by `test-matrix:` points.
    TestDefaults,
    /// Items declare `- { KEY: VALUE, ... }` test matrix points.
    TestMatrix,
}

impl Header {
    /// Parses the frontmatter block at the top of `source`, attributing errors to `unit`.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] if the block is unterminated, names an unknown section,
    /// omits `name:` or `description:`, or contains an invalid declaration.
    pub fn parse(unit: &str, source: &str) -> Result<Self> {
        Self::parse_with_known(unit, source, &BTreeMap::new())
    }

    /// Parses the frontmatter block at the top of `source`, resolving cross-template
    /// type parameter domain references (e.g. `common.Scalar`) against `known`.
    ///
    /// # Errors
    ///
    /// As [`Self::parse`].
    pub fn parse_with_known(
        unit: &str,
        source: &str,
        known: &BTreeMap<String, Self>,
    ) -> Result<Self> {
        let mut header = Self::default();
        let Some(first) = source.lines().next() else {
            return Ok(header);
        };
        if first.trim() != HEADER_OPEN {
            return Ok(header);
        }

        let mut section: Option<Section> = None;
        let mut declared_at: BTreeMap<String, usize> = BTreeMap::new();
        let mut claimed_override_ids: BTreeSet<u32> = BTreeSet::new();
        let mut deferred_override_ids: Vec<(String, usize)> = Vec::new();
        let mut raw_test_defaults: Vec<(usize, String)> = Vec::new();
        let mut raw_matrix: Vec<(usize, String)> = Vec::new();
        let mut name = None;
        let mut description = None;

        for (index, line) in source.lines().enumerate().skip(1) {
            let number = index + 1;
            let raw_trimmed = line.trim();
            if raw_trimmed == HEADER_CLOSE {
                header.end_line = number;
                header.metadata = Some(Metadata {
                    name: require_metadata(unit, number, SECTION_NAME, name)?,
                    description: require_metadata(unit, number, SECTION_DESCRIPTION, description)?,
                });
                let mut next_free_id = 0_u32;
                for (ov_name, ov_line) in deferred_override_ids {
                    while claimed_override_ids.contains(&next_free_id) {
                        if next_free_id >= items::MAX_OVERRIDE_ID {
                            return Err(syntax(
                                unit,
                                ov_line,
                                format!(
                                    "cannot assign implicit `@id` to override `{ov_name}`: all IDs in `0..={}` are taken",
                                    items::MAX_OVERRIDE_ID
                                ),
                            ));
                        }
                        next_free_id += 1;
                    }
                    claimed_override_ids.insert(next_free_id);
                    if let Some(ov) = header.overrides.get_mut(&ov_name) {
                        ov.id = next_free_id;
                    }
                    next_free_id = next_free_id.saturating_add(1);
                }
                header.validate_symbolic_const_collisions(unit)?;
                let (test_type_defaults, test_param_defaults) =
                    header.parse_test_defaults(unit, &raw_test_defaults, known)?;
                for (point_line, raw_item) in raw_matrix {
                    let point = header.parse_test_point(
                        unit,
                        point_line,
                        &raw_item,
                        &test_type_defaults,
                        &test_param_defaults,
                        known,
                    )?;
                    header.test_matrix.push(point);
                }
                return Ok(header);
            }
            let trimmed = reload::strip_yaml_comment(unit, number, raw_trimmed)?;
            if trimmed.is_empty() || trimmed == "-" {
                continue;
            }

            if let Some(item) = trimmed.strip_prefix(ITEM_BULLET) {
                let Some(section) = section else {
                    return Err(syntax(
                        unit,
                        number,
                        format!("item `{ITEM_BULLET}{item}` appears outside a section"),
                    ));
                };
                match section {
                    Section::TestDefaults => {
                        raw_test_defaults.push((number, item.trim().to_owned()));
                    }
                    Section::TestMatrix => {
                        raw_matrix.push((number, item.trim().to_owned()));
                    }
                    Section::Requires => {
                        header
                            .requires
                            .push(IncludeRequirement::parse(unit, number, item)?);
                    }
                    Section::Types | Section::Consts | Section::Params | Section::Overrides => {
                        let mut ctx = items::ItemParseCtx {
                            declared_at: &mut declared_at,
                            claimed_override_ids: &mut claimed_override_ids,
                            deferred_override_ids: &mut deferred_override_ids,
                            known,
                        };
                        header.push_item(unit, number, section, item, &mut ctx)?;
                    }
                }
                continue;
            }

            let mut meta_out = HeaderMetaOut {
                section: &mut section,
                name: &mut name,
                description: &mut description,
                webgpu_push_slot: &mut header.webgpu_push_slot,
                require_portable_fallback: &mut header.require_portable_fallback,
            };
            parse_section_header(unit, number, trimmed, &mut meta_out)?;
        }

        Err(Error::new(unit, 1, ErrorKind::UnterminatedHeader))
    }

    /// Returns the frontmatter `name:` value, if present (matching `md-tmpl`).
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.metadata.as_ref().map(|m| m.name.as_str())
    }

    /// Returns the frontmatter `description:` value, if present (matching `md-tmpl`).
    #[must_use]
    pub fn description(&self) -> Option<&str> {
        self.metadata.as_ref().map(|m| m.description.as_str())
    }

    /// Returns `true` when this template takes at least one caller-supplied `types:` or `params:`
    /// binding (excluding fixed `consts:`, standalone symbolic `enums`, and `overrides:`).
    #[must_use]
    pub fn has_caller_parameters(&self) -> bool {
        !self.types.is_empty() || !self.params.is_empty()
    }

    /// Returns every caller-bindable declaration name (`types:` and `params:`).
    #[must_use]
    pub fn caller_param_names(&self) -> Vec<&str> {
        self.types
            .keys()
            .chain(self.params.keys())
            .map(String::as_str)
            .collect()
    }

    /// Returns every declared name (`types:`, symbolic `enums`, `consts:`, `params:`, `overrides:`).
    #[must_use]
    pub fn declared_names(&self) -> Vec<&str> {
        self.types
            .keys()
            .chain(self.enums.keys())
            .chain(self.consts.keys())
            .chain(self.params.keys())
            .chain(self.overrides.keys())
            .map(String::as_str)
            .collect()
    }

    /// Returns the constraint of `name` if it is a declared `params:` or `consts:` entry.
    #[must_use]
    pub(crate) fn value_constraint_of(&self, name: &str) -> Option<&ValueConstraint> {
        self.params
            .get(name)
            .map(|p| &p.constraint)
            .or_else(|| self.consts.get(name).map(|c| &c.constraint))
    }

    /// Returns the declaration line of `name`, whichever section declared it.
    #[must_use]
    pub fn declaration_line(&self, name: &str) -> Option<usize> {
        self.types
            .get(name)
            .map(|decl| decl.line)
            .or_else(|| self.enums.get(name).map(|decl| decl.line))
            .or_else(|| self.consts.get(name).map(|decl| decl.line))
            .or_else(|| self.params.get(name).map(|decl| decl.line))
            .or_else(|| self.overrides.get(name).map(|decl| decl.line))
    }

    /// Returns the casing that `name` uses, if declared.
    #[must_use]
    pub fn lowering_of(&self, name: &str) -> Option<Case> {
        if self.types.contains_key(name) || self.enums.contains_key(name) {
            Some(Case::Pascal)
        } else if self.consts.contains_key(name)
            || self.params.contains_key(name)
            || self.overrides.contains_key(name)
        {
            Some(Case::ScreamingSnake)
        } else {
            None
        }
    }

    /// Returns `true` if `ident` matches a generated symbolic-enum `const <PREFIX>_<VARIANT>`.
    #[must_use]
    pub(crate) fn is_generated_symbolic_const(&self, ident: &str) -> bool {
        if self.enums.values().any(|sym| {
            sym.variants
                .iter()
                .any(|v| symbolic_variant_const_name(&sym.name, true, v) == ident)
        }) {
            return true;
        }
        let matches_constraint = |decl_name: &str, c: &ValueConstraint| {
            let ValueConstraint::Symbolic {
                type_name,
                variants,
            } = c
            else {
                return false;
            };
            let owner = type_name.as_deref().unwrap_or(decl_name);
            variants
                .iter()
                .any(|v| symbolic_variant_const_name(owner, type_name.is_some(), v) == ident)
        };
        self.params
            .iter()
            .any(|(n, p)| matches_constraint(n, &p.constraint))
            || self
                .consts
                .iter()
                .any(|(n, c)| matches_constraint(n, &c.constraint))
            || self
                .overrides
                .iter()
                .any(|(n, ov)| matches_constraint(n, &ov.constraint))
    }

    /// Rejects a body line that declares a WGSL item named like one of this unit's declarations
    /// (including generated symbolic-enum discriminant constants).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::RedeclaredParam`] naming the item the declaration lowers to.
    pub(crate) fn check_redeclaration(&self, unit: &str, number: usize, line: &str) -> Result<()> {
        let Some(name) = synth::declared_item(line) else {
            return Ok(());
        };
        let lowers_to = if self.types.contains_key(name) {
            Case::Pascal.lowers_to()
        } else if self.params.contains_key(name)
            || self.consts.contains_key(name)
            || self.is_generated_symbolic_const(name)
        {
            Case::ScreamingSnake.lowers_to()
        } else if self.overrides.contains_key(name) {
            "override"
        } else {
            return Ok(());
        };
        Err(Error::new(
            unit,
            number,
            ErrorKind::RedeclaredParam {
                name: name.to_owned(),
                lowers_to,
            },
        ))
    }
}

struct HeaderMetaOut<'a> {
    section: &'a mut Option<Section>,
    name: &'a mut Option<String>,
    description: &'a mut Option<String>,
    webgpu_push_slot: &'a mut Option<PushConstantSlot>,
    require_portable_fallback: &'a mut bool,
}

/// Parses a section header (`name:`, `description:`, `webgpu-push-slot:`, `fallback:`,
/// `types:`, `params:`, `overrides:`, `requires:`, `test-defaults:`, `test-matrix:`).
fn parse_section_header(
    unit: &str,
    number: usize,
    trimmed: &str,
    out: &mut HeaderMetaOut<'_>,
) -> Result<()> {
    let Some((key, value)) = trimmed.split_once(KEY_SEPARATOR) else {
        return Err(syntax(
            unit,
            number,
            format!("expected `key: value` or `{ITEM_BULLET}NAME = TYPE`, found {trimmed:?}"),
        ));
    };
    let value = unquote(value.trim());
    match key.trim() {
        SECTION_NAME => {
            *out.section = None;
            *out.name = Some(value.to_owned());
        }
        SECTION_DESCRIPTION => {
            *out.section = None;
            *out.description = Some(value.to_owned());
        }
        SECTION_WEBGPU_PUSH_SLOT => {
            *out.section = None;
            *out.webgpu_push_slot = Some(parse_webgpu_push_slot(unit, number, value)?);
        }
        SECTION_FALLBACK => {
            *out.section = None;
            match value {
                "required" => *out.require_portable_fallback = true,
                "optional" => *out.require_portable_fallback = false,
                other => {
                    return Err(syntax(
                        unit,
                        number,
                        format!(
                            "`{SECTION_FALLBACK}:` expects `required` or `optional`, found {other:?}"
                        ),
                    ));
                }
            }
        }
        SECTION_TYPES => {
            require_no_inline_value(unit, number, SECTION_TYPES, value)?;
            *out.section = Some(Section::Types);
        }
        SECTION_CONSTS => {
            require_no_inline_value(unit, number, SECTION_CONSTS, value)?;
            *out.section = Some(Section::Consts);
        }
        SECTION_PARAMS => {
            require_no_inline_value(unit, number, SECTION_PARAMS, value)?;
            *out.section = Some(Section::Params);
        }
        SECTION_OVERRIDES => {
            require_no_inline_value(unit, number, SECTION_OVERRIDES, value)?;
            *out.section = Some(Section::Overrides);
        }
        SECTION_REQUIRES => {
            require_no_inline_value(unit, number, SECTION_REQUIRES, value)?;
            *out.section = Some(Section::Requires);
        }
        SECTION_TEST_DEFAULTS => {
            require_no_inline_value(unit, number, SECTION_TEST_DEFAULTS, value)?;
            *out.section = Some(Section::TestDefaults);
        }
        SECTION_TEST_MATRIX => {
            require_no_inline_value(unit, number, SECTION_TEST_MATRIX, value)?;
            *out.section = Some(Section::TestMatrix);
        }
        other => {
            return Err(Error::new(
                unit,
                number,
                ErrorKind::UnknownSection {
                    section: other.to_owned(),
                    expected: SECTIONS.join(DIAGNOSTIC_SEPARATOR),
                },
            ));
        }
    }
    Ok(())
}

/// Parses `webgpu-push-slot: @group(G) @binding(B)` (also tolerating `group(G) binding(B)`
/// and an optional separating comma, while rejecting extra prefix/trailing tokens).
fn parse_webgpu_push_slot(unit: &str, line: usize, raw: &str) -> Result<PushConstantSlot> {
    let err = || {
        syntax(
            unit,
            line,
            format!("`{SECTION_WEBGPU_PUSH_SLOT}:` expects `@group(G) @binding(B)`, found {raw:?}"),
        )
    };
    let mut rest = raw.trim();
    let mut group: Option<u32> = None;
    let mut binding: Option<u32> = None;

    for idx in 0..2 {
        if idx == 1 {
            rest = rest.trim_start();
            if let Some(after_comma) = rest.strip_prefix(',') {
                rest = after_comma.trim_start();
            }
        }
        let (is_group, after_kw) = if let Some(s) = rest
            .strip_prefix("@group")
            .or_else(|| rest.strip_prefix("group"))
        {
            (true, s)
        } else if let Some(s) = rest
            .strip_prefix("@binding")
            .or_else(|| rest.strip_prefix("binding"))
        {
            (false, s)
        } else {
            return Err(err());
        };
        let after_open = after_kw.trim_start().strip_prefix('(').ok_or_else(err)?;
        let (inner, after_close) = after_open.split_once(')').ok_or_else(err)?;
        let trimmed_inner = inner.trim();
        let digits = trimmed_inner.strip_suffix('u').unwrap_or(trimmed_inner);
        let Ok(val) = digits.parse::<u32>() else {
            return Err(err());
        };
        let slot_target = if is_group { &mut group } else { &mut binding };
        if slot_target.replace(val).is_some() {
            return Err(err());
        }
        rest = after_close;
    }

    if !rest.trim().is_empty() {
        return Err(err());
    }
    match (group, binding) {
        (Some(group), Some(binding)) => Ok(PushConstantSlot { group, binding }),
        _ => Err(err()),
    }
}

/// Builds an [`ErrorKind::InvalidHeaderSyntax`].
pub(super) fn syntax(unit: &str, line: usize, message: String) -> Error {
    Error::new(unit, line, ErrorKind::InvalidHeaderSyntax { message })
}

/// Unwraps a mandatory metadata value, or reports it missing.
fn require_metadata(unit: &str, line: usize, key: &str, value: Option<String>) -> Result<String> {
    value.filter(|v| !v.is_empty()).ok_or_else(|| {
        Error::new(
            unit,
            line,
            ErrorKind::MissingMetadata {
                key: key.to_owned(),
            },
        )
    })
}

/// Rejects `types: something` — a list section opens a block, it does not take a value.
fn require_no_inline_value(unit: &str, line: usize, key: &str, value: &str) -> Result<()> {
    if value.is_empty() {
        Ok(())
    } else {
        Err(syntax(
            unit,
            line,
            format!("`{key}:` opens a list of `{ITEM_BULLET}` items and takes no inline value"),
        ))
    }
}

/// Strips one layer of matching quotes from a metadata value.
pub(super) fn unquote(value: &str) -> &str {
    for quote in [DOUBLE_QUOTE, SINGLE_QUOTE] {
        if value.len() >= 2 && value.starts_with(quote) && value.ends_with(quote) {
            return value
                .get(quote.len_utf8()..value.len().saturating_sub(quote.len_utf8()))
                .unwrap_or(value);
        }
    }
    value
}

/// Returns `true` if `line` contains `ident` as a whole WGSL identifier.
#[must_use]
pub fn contains_ident(line: &str, ident: &str) -> bool {
    if ident.is_empty() {
        return false;
    }
    let mut from = 0_usize;
    while let Some(found) = line.get(from..).and_then(|rest| rest.find(ident)) {
        let start = from.saturating_add(found);
        let end = start.saturating_add(ident.len());
        let before_ok = line
            .get(..start)
            .and_then(|head| head.chars().next_back())
            .is_none_or(|c| !is_identifier_char(c));
        let after_ok = line
            .get(end..)
            .and_then(|tail| tail.chars().next())
            .is_none_or(|c| !is_identifier_char(c));
        if before_ok && after_ok {
            return true;
        }
        let step = line
            .get(start..)
            .and_then(|tail| tail.chars().next())
            .map_or(1, char::len_utf8);
        from = start.saturating_add(step);
    }
    false
}

/// Normalizes an `//!include` target into its extension-free relative path.
#[must_use]
pub fn normalize_include_key(raw: &str) -> &str {
    let trimmed = raw.trim().trim_start_matches(RELATIVE_PREFIX);
    trimmed
        .strip_suffix(TMPL_WGSL_EXTENSION)
        .or_else(|| trimmed.strip_suffix(TMPL_WESL_EXTENSION))
        .or_else(|| trimmed.strip_suffix(TMPL_METAL_EXTENSION))
        .or_else(|| trimmed.strip_suffix(TMPL_GLSL_EXTENSION))
        .unwrap_or(trimmed)
}

/// Reduces an `//!include` target to its bare file stem, the include namespace.
#[must_use]
pub fn include_stem(raw: &str) -> &str {
    let normalized = normalize_include_key(raw);
    normalized
        .rsplit(PATH_SEPARATOR)
        .next()
        .unwrap_or(normalized)
}

/// Returns the 1-based closing line of the `/*! --- ... --- */` frontmatter block,
/// or `0` when `source` has no terminated frontmatter block.
///
/// Matches [`Header::end_line`] so body scanners can skip frontmatter even when a
/// full header parse has not been run.
#[must_use]
pub(crate) fn frontmatter_end_line(source: &str) -> usize {
    let Some(first) = source.lines().next() else {
        return 0;
    };
    if first.trim() != HEADER_OPEN {
        return 0;
    }
    for (index, line) in source.lines().enumerate().skip(1) {
        if line.trim() == HEADER_CLOSE {
            return index.saturating_add(1);
        }
    }
    0
}

/// Extracts the bare `name:` value from a frontmatter block without resolving cross-template refs.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub(crate) fn extract_raw_header_name(source: &str, end_line: usize) -> Option<String> {
    if end_line <= 1 {
        return None;
    }
    let mut last = None;
    for line in source.lines().skip(1).take(end_line.saturating_sub(2)) {
        let trimmed = reload::strip_yaml_comment_lossy(line);
        if let Some((key, val)) = trimmed.split_once(KEY_SEPARATOR)
            && key.trim() == SECTION_NAME
        {
            let name = unquote(val.trim());
            if !name.is_empty() {
                last = Some(name.to_owned());
            }
        }
    }
    last
}

/// Extracts every cross-template `<stem>.<Name>` domain or constant reference stem declared under
/// `types:`, `consts:`, `params:`, `test-defaults:`, or `test-matrix:` inside `1..end_line`.
#[must_use]
pub(crate) fn extract_header_type_ref_stems(source: &str, end_line: usize) -> Vec<String> {
    if end_line <= 1 {
        return Vec::new();
    }
    let push_dotted_stem = |token: &str, out: &mut Vec<String>| {
        const_eval::collect_expr_ref_stems(unquote(token.trim()), out);
    };
    let mut out = Vec::new();
    let mut current: Option<&str> = None;
    for line in source.lines().skip(1).take(end_line.saturating_sub(2)) {
        let trimmed = reload::strip_yaml_comment_lossy(line);
        if trimmed.is_empty() || trimmed == "-" {
            continue;
        }
        if let Some(item) = trimmed.strip_prefix(ITEM_BULLET) {
            match current {
                Some(SECTION_TEST_DEFAULTS) => {
                    if let Some((_name, rhs)) = matrix::split_test_default_item(item) {
                        push_dotted_stem(rhs, &mut out);
                    }
                }
                Some(SECTION_TYPES | SECTION_CONSTS | SECTION_PARAMS | SECTION_OVERRIDES) => {
                    let (declaration, default_opt) = match item.split_once(DEFAULT_SEPARATOR) {
                        Some((decl, def)) => (decl, Some(def)),
                        None => (item, None),
                    };
                    if let Some((_name, rhs)) = declaration
                        .split_once(TYPE_SEPARATOR)
                        .or_else(|| declaration.split_once(KEY_SEPARATOR))
                    {
                        push_dotted_stem(rhs, &mut out);
                    }
                    if let Some(default_raw) = default_opt {
                        push_dotted_stem(default_raw, &mut out);
                    }
                }
                Some(SECTION_TEST_MATRIX) => {
                    if let Some(inner) = item
                        .trim()
                        .strip_prefix('{')
                        .and_then(|s| s.strip_suffix('}'))
                    {
                        for pair in inner.split(LIST_SEPARATOR) {
                            if let Some((_k, v)) = pair.split_once(KEY_SEPARATOR) {
                                push_dotted_stem(v, &mut out);
                            }
                        }
                    }
                }
                _ => {}
            }
            continue;
        }
        if let Some((key, _val)) = trimmed.split_once(KEY_SEPARATOR) {
            current = Some(key.trim());
        }
    }
    out
}

#[cfg(test)]
mod tests;
