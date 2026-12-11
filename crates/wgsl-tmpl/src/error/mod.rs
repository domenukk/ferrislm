//! Typed template errors, each carrying the unit and line it came from.

mod hints;

pub(crate) use hints::condition_token_hint;

use crate::{
    condition::ConditionSyntaxError,
    header::{TMPL_GLSL_EXTENSION, TMPL_METAL_EXTENSION, TMPL_WESL_EXTENSION, TMPL_WGSL_EXTENSION},
    names::Case,
    param::ScalarType,
};

/// The entry point source is reported under this name in include diagnostics.
pub const ROOT_UNIT: &str = "<root>";

/// A template error, located at a specific line of a specific unit.
///
/// The unit is either [`ROOT_UNIT`] for the entry point source or the name of the
/// include the error was found in, so a diagnostic points at the file a human can
/// actually open rather than at an offset into the spliced result.
///
/// [`ErrorKind`] is boxed: it carries the offending identifiers by value, so an unboxed
/// `Result<T>` would make every caller pay for the error path on the success path too.
#[derive(Debug, Clone, PartialEq, Eq, Hash, thiserror::Error)]
#[error("{unit}:{line}: {kind}")]
pub struct Error {
    unit: String,
    line: usize,
    kind: Box<ErrorKind>,
}

impl Error {
    /// Builds an error attributed to `unit` at the one-based `line`.
    #[must_use]
    pub fn new(unit: impl Into<String>, line: usize, kind: ErrorKind) -> Self {
        Self {
            unit: unit.into(),
            line,
            kind: Box::new(kind),
        }
    }

    /// The include the error occurred in, or [`ROOT_UNIT`] for the entry point source.
    #[must_use]
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// One-based line number within that unit.
    ///
    /// Zero when the error concerns a whole file rather than a line, as for
    /// [`ErrorKind::Io`].
    #[must_use]
    pub const fn line(&self) -> usize {
        self.line
    }

    /// What went wrong, without the `unit:line` prefix that [`Display`] adds.
    ///
    /// [`Display`]: core::fmt::Display
    #[must_use]
    pub fn kind(&self) -> &ErrorKind {
        &self.kind
    }
}

/// The category of a template [`Error`].
///
/// The variants are grouped by the phase that raises them: frontmatter parsing, binding
/// a [`crate::Template`]'s arguments against a unit's declarations, checking the body
/// against the resulting scope, and structural directive balance.
#[derive(Debug, Clone, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum ErrorKind {
    // ---------------------------------------------------------------- frontmatter --
    /// A `/*! --- ... --- */` frontmatter block was opened but never closed.
    #[error("unterminated `/*! --- ... --- */` frontmatter block")]
    UnterminatedHeader,

    /// A `.tmpl.wgsl` source has no frontmatter block at all.
    #[error(
        "missing `/*! --- ... --- */` frontmatter block; every template must declare `name:` and `description:`"
    )]
    MissingHeader,

    /// A shader source does not use a template extension (`*.tmpl.{wgsl,wesl,metal,glsl}`), so it
    /// could never be validated.
    ///
    /// Shader trees are swept by extension, so tolerating a bare shader extension would let a
    /// file opt out of every check in this catalogue simply by being renamed.
    #[error(
        "shader sources must use a template extension (`*{TMPL_WGSL_EXTENSION}`, `*{TMPL_WESL_EXTENSION}`, `*{TMPL_METAL_EXTENSION}`, or `*{TMPL_GLSL_EXTENSION}`)"
    )]
    NotATemplate,

    /// A line inside the frontmatter block was malformed.
    #[error("invalid frontmatter syntax: {message}")]
    InvalidHeaderSyntax {
        /// Human-readable description of the syntax error.
        message: String,
    },

    /// The frontmatter opened a section the language does not define.
    #[error(
        "unknown frontmatter section `{section}:` (expected one of: {expected}){}",
        hints::section_hint(section, expected)
    )]
    UnknownSection {
        /// The section key as written.
        section: String,
        /// Comma-separated list of the sections the language defines.
        expected: String,
    },

    /// A mandatory frontmatter metadata key was absent or empty.
    #[error("frontmatter is missing a non-empty `{key}:`")]
    MissingMetadata {
        /// The absent key, `name` or `description`.
        key: String,
    },

    /// The frontmatter `name:` does not match the file it is declared in.
    #[error("frontmatter declares `name: {declared}` but the file stem is `{expected}`")]
    NameMismatch {
        /// The name as written in the frontmatter.
        declared: String,
        /// The file stem the name must equal.
        expected: String,
    },

    /// Two declarations in one frontmatter share a name.
    #[error("duplicate declaration `{name}`; already declared on line {first_line}")]
    DuplicateDeclaration {
        /// The repeated name.
        name: String,
        /// The one-based line of the first declaration.
        first_line: usize,
    },

    /// A declaration name is not in the casing its target WGSL construct requires.
    #[error("`{name}` must be {expected} because it lowers to a WGSL `{lowers_to}` declaration")]
    InvalidCasing {
        /// The offending name.
        name: String,
        /// The required casing, e.g. `PascalCase`.
        expected: &'static str,
        /// The WGSL construct that dictates the casing, e.g. `alias`.
        lowers_to: &'static str,
    },

    /// A declaration name collides with a WGSL keyword or predeclared type.
    #[error("`{name}` is a reserved WGSL name and cannot be used for a declaration")]
    ReservedName {
        /// The reserved name.
        name: String,
    },

    /// A `params:`, `consts:`, or `overrides:` entry was annotated with an unknown type.
    #[error(
        "`{name}` is annotated `{token}`, which is not a value-parameter type (expected one of: {expected}){}",
        hints::param_type_hint(token)
    )]
    UnknownParamType {
        /// The parameter name.
        name: String,
        /// The unrecognized annotation.
        token: String,
        /// Comma-separated list of the accepted spellings.
        expected: String,
    },

    /// A `types:` domain listed something other than a WGSL type.
    #[error(
        "`{name}` lists `{token}` in its domain, which is not a WGSL type{}",
        hints::domain_type_hint(token)
    )]
    UnknownDomainType {
        /// The type-parameter name.
        name: String,
        /// The unrecognized variant.
        token: String,
    },

    /// A `types:` entry declared an empty domain.
    #[error("`{name}` declares an empty domain; a type parameter needs at least one variant")]
    EmptyTypeDomain {
        /// The type-parameter name.
        name: String,
    },

    /// A `:= DEFAULT` did not parse as a value of the declaration's own type.
    #[error("default for `{name}` is {actual:?}, which is not a valid {expected} value")]
    InvalidDefault {
        /// The declaration name.
        name: String,
        /// The type the default was checked against.
        expected: String,
        /// The default as written.
        actual: String,
    },

    /// A parameterized top-level kernel omitted a `test-matrix:` frontmatter section.
    #[error("kernel `{stem}` declares parameters but has no `test-matrix:` entries")]
    MissingTestMatrix {
        /// The kernel's file stem.
        stem: String,
    },

    // -------------------------------------------------------------------- binding --
    /// A declaration with no default was never bound.
    #[error("missing binding for `{name}` (expected {expected}); it has no `:= default`")]
    MissingBinding {
        /// The unbound declaration name.
        name: String,
        /// Description of what a valid binding looks like.
        expected: String,
    },

    /// A binding named something the template does not declare.
    #[error(
        "`{name}` is not declared by this template (declared: {declared}){}",
        hints::did_you_mean_csv(name, declared)
    )]
    UnknownBinding {
        /// The name that was bound.
        name: String,
        /// Comma-separated list of names the template declares.
        declared: String,
    },

    /// A type parameter was bound to a type outside its declared domain.
    #[error(
        "`{name}` cannot be bound to `{actual}`; its domain is enum({domain}){}",
        hints::did_you_mean_csv(actual, domain)
    )]
    TypeNotInDomain {
        /// The type-parameter name.
        name: String,
        /// The offending type.
        actual: String,
        /// Comma-separated list of the domain's variants.
        domain: String,
    },

    /// A closed-domain value parameter (`u32 enum(...)` / `i32 enum(...)`) was bound to a value outside its domain.
    #[error(
        "`{name}` cannot be bound to `{actual}`; its domain is enum({domain}){}",
        hints::did_you_mean_csv(actual, domain)
    )]
    ValueNotInDomain {
        /// The value-parameter name.
        name: String,
        /// The offending value literal.
        actual: String,
        /// Comma-separated list of the allowed literals.
        domain: String,
    },

    /// A range-bounded value parameter (`u32(1..=256)`) was bound to a value outside its declared range.
    #[error("`{name}` cannot be bound to `{actual}`; its valid range is {range}")]
    ValueOutOfRange {
        /// The value-parameter name.
        name: String,
        /// The offending value literal.
        actual: String,
        /// Formatted valid range (e.g. `1..=256`).
        range: String,
    },

    /// A value parameter was bound to a value of the wrong type.
    #[error("`{name}` is declared {expected} but was bound to a {actual} value")]
    ValueTypeMismatch {
        /// The value-parameter name.
        name: String,
        /// The declared type.
        expected: ScalarType,
        /// The type of the value that was bound.
        actual: ScalarType,
    },

    /// A binding crossed parameter namespaces (`types:` vs `params:`).
    ///
    /// Raised when a caller binds a `types:` declaration using a value setter (such as
    /// [`crate::Template::define_u32`]) or binds a `params:` declaration using
    /// [`crate::Template::define_type`].
    #[error("`{name}` is declared as {expected}, but was bound to {actual}")]
    BindingKindMismatch {
        /// The bound declaration name.
        name: String,
        /// The declared parameter kind and type/domain.
        expected: String,
        /// What the caller supplied instead.
        actual: String,
    },

    /// An `f32` or `f16` value parameter was bound to a non-finite or out-of-range float.
    #[error(
        "`{name}` was bound to non-finite or out-of-range float value `{actual}`; WGSL float literals must be finite and in range"
    )]
    NonFiniteValue {
        /// The value-parameter name.
        name: String,
        /// The rendered non-finite float value.
        actual: String,
    },

    /// An `//!include "..." with K = V` passed a `K` the included fragment does not declare.
    #[error(
        "`{param}` is not declared by include {include:?} (declared: {declared}){}",
        hints::did_you_mean_csv(param, declared)
    )]
    UndeclaredIncludeBinding {
        /// Target include path or stem.
        include: String,
        /// The undeclared parameter passed in `with`.
        param: String,
        /// Comma-separated list of parameters the included fragment declares.
        declared: String,
    },

    /// An `//!include "..." with K = V1, K = V2` bound the same parameter `K` more than once.
    #[error("duplicate binding `{param}` in `//!include {include:?}`")]
    DuplicateIncludeBinding {
        /// Target include path or stem.
        include: String,
        /// The parameter bound more than once.
        param: String,
    },

    /// An `//!include "..." with K = V` gave a `V` that is neither a literal nor a bound name.
    #[error(
        "cannot resolve `{param} = {value}` for include {include:?}: not a {expected} literal, and no such binding is in scope"
    )]
    UnresolvableIncludeBinding {
        /// Target include path or stem.
        include: String,
        /// The parameter being bound.
        param: String,
        /// The right-hand side as written.
        value: String,
        /// What the parameter's declaration expects.
        expected: String,
    },

    /// An `//!include "..." with K = V` gave a `V` that can never satisfy `K`'s declaration.
    ///
    /// Raised by build-time validation, where `V` is known to be a literal of the wrong
    /// type, or a declaration of the including unit whose kind, type, or domain does not
    /// fit `K`. A type parameter may only be forwarded into a domain that contains every
    /// variant of its own, so no value it can take at run time is ever rejected.
    #[error("include {include:?} declares `{param}` as {expected}, but `with` binds it to {found}")]
    IncludeBindingMismatch {
        /// Target include path or stem.
        include: String,
        /// The parameter being bound.
        param: String,
        /// What the fragment's declaration expects.
        expected: String,
        /// What the including unit supplied, described with its own declaration.
        found: String,
    },

    // ----------------------------------------------------------------------- body --
    /// A declared parameter is never referenced in the body it was declared in.
    #[error(
        "unused declaration `{name}`; reference it in the body or remove it from the frontmatter"
    )]
    UnusedParam {
        /// The unused declaration name.
        name: String,
    },

    /// The body declares a WGSL item whose name collides with a frontmatter declaration.
    #[error(
        "`{name}` is declared in frontmatter and lowered to a WGSL `{lowers_to}`; the body must not redeclare it"
    )]
    RedeclaredParam {
        /// The colliding name.
        name: String,
        /// The WGSL construct the frontmatter declaration lowers to.
        lowers_to: &'static str,
    },

    /// Two units contributed contradictory declarations for one module-scope name.
    #[error("conflicting declarations for `{name}`: `{first}` and `{second}`")]
    ConflictingDeclaration {
        /// The contested name.
        name: String,
        /// The declaration already recorded, rendered as WGSL.
        first: String,
        /// The declaration that contradicts it, rendered as WGSL.
        second: String,
    },

    /// A `{{NAME}}` appeared outside a `//!panic` or `//!assert` diagnostic message.
    #[error(
        "`{{{{{name}}}}}` is only valid inside a `//!panic` or `//!assert` message; declared parameters are native WGSL identifiers"
    )]
    PlaceholderOutsidePanic {
        /// The placeholder name.
        name: String,
    },

    /// An `//!if` / `//!elif` condition is outside the grammar.
    #[error("malformed condition `{condition}`: {reason}")]
    ConditionSyntax {
        /// The condition as written.
        condition: String,
        /// What the parser objected to.
        reason: ConditionSyntaxError,
    },

    /// A condition named something the unit does not declare.
    #[error(
        "`//!if` references undeclared parameter `{name}` (declared value parameters: {declared}){}",
        hints::did_you_mean_csv(name, declared)
    )]
    UndeclaredConditionParam {
        /// The undeclared name.
        name: String,
        /// Comma-separated list of the unit's value parameters.
        declared: String,
    },

    /// A condition used a `types:` parameter or symbolic `enum(...)` directly as a truth value
    /// or `==`/`!=` operand instead of matching its variants.
    #[error(
        "type or symbolic enum `{name}` cannot be evaluated as a truth value or compared with `==`; match it with `//!if match {name} case <variant>` or `//!match {name}`"
    )]
    TypeParamInCondition {
        /// The type parameter or symbolic enum parameter name.
        name: String,
    },

    /// A condition named a pipeline `overrides:` declaration.
    #[error(
        "pipeline override `{name}` cannot appear in a template condition or `//!assert`: overrides are resolved at pipeline creation time, not template expansion time"
    )]
    OverrideInCondition {
        /// The override declaration name.
        name: String,
    },

    /// A condition or `//!assert` divided or took modulo by zero.
    #[error("division or modulo by zero in condition `{condition}`")]
    DivisionByZero {
        /// The offending condition expression.
        condition: String,
    },

    /// A literal appeared where no parameter gives it a type.
    #[error(
        "literal `{literal}` has no type of its own; a condition operand must be, or be compared against, a declared parameter"
    )]
    ConstantCondition {
        /// The literal as written.
        literal: String,
    },

    /// The two sides of a comparison have different declared types.
    #[error("cannot compare `{left}` ({left_ty}) with `{right}` ({right_ty})")]
    ConditionTypeMismatch {
        /// The left operand as written.
        left: String,
        /// Its type.
        left_ty: ScalarType,
        /// The right operand as written.
        right: String,
        /// Its type.
        right_ty: ScalarType,
    },

    /// A literal does not read as the type of the operand it is compared against.
    #[error("literal `{literal}` is not a valid {expected}, the type of `{other}`")]
    ConditionLiteralMismatch {
        /// The literal as written.
        literal: String,
        /// The type the other operand has.
        expected: ScalarType,
        /// The other operand as written.
        other: String,
    },

    /// An ordering or arithmetic operator (`<`, `>`, `<=`, `>=`, `+`, `-`, `*`, `/`, `%`) was applied to `bool` operands.
    #[error(
        "`{condition}` applies a numeric operator to `bool` values; ordering and arithmetic operators need numeric operands"
    )]
    BoolOrdering {
        /// The comparison as written.
        condition: String,
    },

    /// A `//!match` or `match ... case` named something that is neither a `types:` parameter nor an `enum(...)` declaration.
    #[error(
        "`//!match {name}` requires a `types:` parameter or `enum(...)` declaration (declared: {declared}){}",
        hints::did_you_mean_csv(name, declared)
    )]
    UndeclaredTypeParam {
        /// The name that was matched.
        name: String,
        /// Comma-separated list of the unit's type parameters.
        declared: String,
    },

    /// A `//!case` label named a variant outside the matched parameter's domain.
    #[error(
        "`//!case {variant}` is outside the domain of `{param}` (enum({expected})){}",
        hints::did_you_mean_csv(variant, expected)
    )]
    UnknownMatchVariant {
        /// The parameter being matched.
        param: String,
        /// The unrecognized variant.
        variant: String,
        /// Comma-separated list of the declared variants.
        expected: String,
    },

    /// A `//!case` label repeated a variant already matched in the same `//!match` block.
    #[error(
        "duplicate `//!case {variant}` in `//!match {param}`; each variant may appear at most once"
    )]
    DuplicateMatchVariant {
        /// The parameter being matched.
        param: String,
        /// The repeated variant.
        variant: String,
    },

    /// A `//!match` covered neither every variant nor an `//!else` catch-all.
    #[error("non-exhaustive `//!match {param}`: missing {missing}; add the arms or an `//!else`")]
    NonExhaustiveMatch {
        /// The parameter being matched.
        param: String,
        /// Comma-separated list of the uncovered variants.
        missing: String,
    },

    /// A `//!panic "..."` was reached in an active branch.
    #[error("explicit template panic: {message}")]
    ExplicitPanic {
        /// The interpolated panic message.
        message: String,
    },

    /// A `//!assert <cond> : "msg"` invariant evaluated to `false`.
    #[error("template assertion `{condition}` failed: {message}")]
    AssertionFailed {
        /// The failing condition expression.
        condition: String,
        /// The interpolated failure diagnostic message.
        message: String,
    },

    /// A conditional branch (`//!if`, `//!elif`, or `//!else`) is statically unsatisfiable
    /// over the finite declared domains of its parameters.
    #[error(
        "unreachable conditional branch `{branch}`; no combination of declared parameter values can take this branch"
    )]
    UnreachableBranch {
        /// Description of the dead branch (`//!if ...`, `//!elif ...`, or `//!else`).
        branch: String,
    },

    /// An `//!include` target declared a `requires:` contract item not satisfied by the including module.
    #[error(
        "include {include:?} requires `{requirement}`, which is not declared by the including module"
    )]
    UnsatisfiedIncludeContract {
        /// Target include path or stem.
        include: String,
        /// The unmet requirement (e.g. `fn load_weight` or `var in_q8: storage<read>`).
        requirement: String,
    },

    /// Lowering `var<push_constant>` to WebGPU/WESL `@group(G) @binding(B) var<uniform>` collided
    /// with an existing `@group(G) @binding(B)` declaration in the same shader.
    #[error(
        "WebGPU push-constant lowering collides with existing `@group({group}) @binding({binding})` declaration; move the binding or set `webgpu-push-slot:` in frontmatter"
    )]
    PushConstantSlotCollision {
        /// Colliding bind group index.
        group: u32,
        /// Colliding binding slot index.
        binding: u32,
    },

    /// A module-scope WESL `import` statement failed WESL path/collection syntax validation
    /// or appeared in a non-WGSL/WESL template (`.tmpl.metal` / `.tmpl.glsl`).
    #[error("invalid WESL `import` statement: {message}")]
    InvalidWeslImport {
        /// Human-readable description of the malformed import construct.
        message: String,
    },

    /// A WESL `@if`, `@elif`, or `@else` conditional attribute failed WESL feature-flag syntax
    /// or structural chain validation.
    #[error("malformed WESL `{attr}` attribute: {reason}")]
    InvalidWeslCondAttr {
        /// Offending attribute name (`@if`, `@elif`, or `@else`).
        attr: String,
        /// Why the attribute was rejected.
        reason: String,
    },

    /// A WESL `@if(...)` or `@elif(...)` attribute referenced a frontmatter declaration
    /// (`types:`, `params:`, or `overrides:`), which WESL conditional translation would
    /// silently evaluate as an unset link-time feature flag rather than reading the lowered item.
    #[error(
        "frontmatter declaration `{name}` cannot appear in WESL `{attr}(...)`: WESL conditional attributes evaluate link-time feature flags rather than `const`/`alias`/`override` items; use `//!if` or `//!match`"
    )]
    DeclarationInWeslCondAttr {
        /// Offending attribute (`@if` or `@elif`).
        attr: String,
        /// Declared frontmatter name referenced inside the attribute.
        name: String,
    },

    // ----------------------------------------------------------------- structural --
    /// A `//!` comment named a directive the language does not define.
    #[error(
        "unknown directive `//!{directive}`{}",
        hints::directive_hint(directive)
    )]
    UnknownDirective {
        /// The directive text as written, without the leading `//!`.
        directive: String,
    },

    /// An `//!else` appeared outside any `//!if` or `//!match` block.
    #[error("`//!else` without a matching `//!if` or `//!match`")]
    DanglingElse,

    /// An `//!elif` appeared outside any `//!if` block.
    #[error("`//!elif` without a matching `//!if`")]
    DanglingElif,

    /// An `//!endif` appeared outside any `//!if` block.
    #[error("`//!endif` without a matching `//!if`")]
    DanglingEndif,

    /// A second `//!else` appeared in the same block.
    #[error("a second `//!else` in the same block")]
    RepeatedElse,

    /// An `//!elif` appeared after an `//!else` in the same block.
    #[error("`//!elif` after `//!else` in the same block")]
    ElifAfterElse,

    /// The unit ended while `//!if` blocks were still open.
    #[error("{count} unterminated `//!if` block(s)")]
    UnterminatedConditional {
        /// How many blocks were still open at end of unit.
        count: usize,
    },

    /// A `//!case` appeared outside any `//!match` block.
    #[error("`//!case` without a matching `//!match`")]
    DanglingCase,

    /// An `//!endmatch` appeared outside any `//!match` block.
    #[error("`//!endmatch` without a matching `//!match`")]
    DanglingEndMatch,

    /// A `//!case` appeared after `//!else` in the same `//!match` block.
    #[error("`//!case` after `//!else` in the same `//!match` block")]
    CaseAfterElse,

    /// The unit ended while a `//!match` block was still open.
    #[error("unterminated `//!match` block")]
    UnterminatedMatch,

    /// An `//!include` named a source that was never registered.
    #[error(
        "unknown include {name:?} (available: {available}){}",
        hints::include_hint(name, available)
    )]
    UnknownInclude {
        /// The requested include name.
        name: String,
        /// The names that were registered, for the diagnostic.
        available: String,
    },

    /// An `//!include` named a fragment that is already being expanded further up the
    /// include chain.
    ///
    /// Splicing is textual, so a fragment that reaches itself has no finite expansion.
    #[error(
        "`//!include` cycle: {chain}; a fragment cannot include itself, directly or through another fragment"
    )]
    IncludeCycle {
        /// The include stems from the outermost open fragment to the repeated one.
        chain: String,
    },

    /// An `//!include` appeared inside a `{ ... }` block (such as a `fn` or `struct` body)
    /// instead of at module scope.
    #[error(
        "`//!include {target:?}` is inside a `{{ ... }}` block; `//!include` is only permitted at module scope (define top-level structs and functions in the included fragment instead of splicing statement blocks)"
    )]
    IncludeInsideBlock {
        /// The target of the disallowed mid-block `//!include`.
        target: String,
    },

    /// A WESL `import` statement appeared inside a `{ ... }` block (such as a `fn`, `struct`,
    /// or compound `@if(...) { ... }` block) instead of at module scope.
    #[error(
        "WESL `import` statement `{statement}` is inside a `{{ ... }}` block; `import` is only permitted at module scope"
    )]
    ImportInsideBlock {
        /// Abbreviated snippet of the disallowed mid-block `import` statement.
        statement: String,
    },

    /// A `{{` was opened and never closed.
    #[error("unterminated `{{{{` placeholder")]
    UnterminatedPlaceholder,

    /// A `}}` appeared in a `//!panic` or `//!assert` message with no `{{` opening it.
    #[error("stray `}}}}` in a `//!panic` or `//!assert` message with no matching `{{{{`")]
    StrayPlaceholderClose,

    /// A `{{}}` placeholder had no name between the braces.
    #[error("empty `{{{{}}}}` placeholder")]
    EmptyPlaceholder,

    /// A `{{NAME}}` placeholder had a name that is not an identifier.
    #[error("invalid placeholder name `{{{{{name}}}}}`")]
    InvalidPlaceholder {
        /// The invalid placeholder name.
        name: String,
    },

    /// A `//!panic` or `//!assert` message referenced a name that is not bound in the unit's scope.
    #[error("diagnostic message references unbound `{{{{{name}}}}}` (in scope: {available})")]
    UnboundPanicPlaceholder {
        /// The placeholder name.
        name: String,
        /// Comma-separated list of the names in scope.
        available: String,
    },

    /// A `/* ... */` block comment in the shader body was never closed before end of file.
    #[error("unterminated `/* ... */` block comment")]
    UnterminatedBlockComment,

    // -------------------------------------------------------------------- codegen --
    /// A shader's file stem cannot be a Rust module name.
    ///
    /// The generated typed API gives every template a module named after its stem, so a
    /// stem that is not a lowercase Rust identifier has nowhere to go.
    #[error("shader stem `{name}` is not a lowercase Rust identifier, so it cannot name a module")]
    NotARustModule {
        /// The offending file stem.
        name: String,
    },

    /// Two declarations lower to the same field of the generated `Params` struct.
    ///
    /// The two sections have different casings, so `Scalar` and `SCALAR` are distinct
    /// declarations in WGSL, yet both would be a field called `scalar` in Rust.
    #[error("`{first}` and `{second}` both lower to the Rust field `{field}`; rename one")]
    FieldCollision {
        /// The declaration seen first, in declaration order.
        first: String,
        /// The declaration that collides with it.
        second: String,
        /// The Rust field name both map to.
        field: String,
    },

    /// A declaration lowers to a Rust name that is unusable or already taken.
    ///
    /// Covers the keywords that have no raw-identifier spelling (`crate`, `self`,
    /// `super`) and the item names the generated module defines for itself.
    #[error("`{name}` lowers to Rust `{lowered}`, which is reserved: {reason}")]
    ReservedRustName {
        /// The declaration name as written in the frontmatter.
        name: String,
        /// The Rust identifier it lowers to.
        lowered: String,
        /// Why that identifier cannot be used.
        reason: &'static str,
    },

    /// A shader directory or file could not be read.
    ///
    /// Only produced by the build-script helpers in [`crate::build_support`].
    #[error("{message}")]
    Io {
        /// The underlying failure, already formatted with the path involved.
        message: String,
    },

    /// Two shaders in one directory share a file stem.
    ///
    /// Stems are the `//!include` namespace and the generated module names, so two
    /// files that differ only by directory would be indistinguishable to both.
    /// Only produced by the build-script helpers in [`crate::build_support`].
    #[error(
        "two shaders share the stem `{stem}` ({first} and {second}); stems are the `//!include` namespace and must be unique"
    )]
    DuplicateStem {
        /// The shared stem.
        stem: String,
        /// Root-relative path of the shader that claimed the stem first.
        first: String,
        /// Root-relative path of the shader that collides with it.
        second: String,
    },

    /// No candidate shader variant in a fallback chain is supported by the device's
    /// available [`crate::DeviceFeatures`].
    #[error(
        "no variant of shader `{shader}` is supported on device features [{available}] ({missing_summary})"
    )]
    NoSupportedFallback {
        /// Shader template name.
        shader: String,
        /// Formatted capabilities available on the target device.
        available: String,
        /// Per-candidate summary of missing required capabilities.
        missing_summary: String,
    },

    /// A shader declaring `fallback: required` in frontmatter has no `test-matrix:` point
    /// compilable on [`crate::DeviceFeatures::WEBGPU_BASELINE`].
    #[error(
        "shader `{shader}` declares `fallback: required`, but every `test-matrix:` point requires optional GPU features ({missing_summary})"
    )]
    MissingPortableFallback {
        /// Shader template name.
        shader: String,
        /// Per-point summary of required non-baseline capabilities.
        missing_summary: String,
    },

    /// A hot-reloaded template altered its compile-time frontmatter contract (`types:`,
    /// `params:`, or `overrides:`) relative to the compiled `Params` / `Overrides` types.
    #[error("frontmatter declarations mutated on reload: {details}")]
    DeclarationsMutated {
        /// Human-readable description of added, removed, or retyped declarations.
        details: String,
    },
}

impl ErrorKind {
    /// Total number of [`ErrorKind`] variants reachable through single-unit
    /// [`crate::validate_source`] (and also exercised by [`crate::build_support::lint_shader_dir`]).
    pub const VALIDATION_REACHABLE_COUNT: usize = 65;

    /// Builds an [`Self::InvalidCasing`] from the casing a declaration must use.
    #[must_use]
    pub fn invalid_casing(name: impl Into<String>, expected: Case) -> Self {
        Self::InvalidCasing {
            name: name.into(),
            expected: expected.as_str(),
            lowers_to: expected.lowers_to(),
        }
    }

    /// Returns `true` when this error category can be produced by single-unit structural
    /// source validation ([`crate::validate_source`]) without runtime argument binding,
    /// Rust codegen lowering, or multi-file directory I/O.
    #[must_use]
    pub const fn is_validation_reachable(&self) -> bool {
        match self {
            Self::UnterminatedHeader
            | Self::MissingHeader
            | Self::NotATemplate
            | Self::InvalidHeaderSyntax { .. }
            | Self::UnknownSection { .. }
            | Self::MissingMetadata { .. }
            | Self::NameMismatch { .. }
            | Self::DuplicateDeclaration { .. }
            | Self::InvalidCasing { .. }
            | Self::ReservedName { .. }
            | Self::UnknownParamType { .. }
            | Self::UnknownDomainType { .. }
            | Self::EmptyTypeDomain { .. }
            | Self::InvalidDefault { .. }
            | Self::MissingBinding { .. }
            | Self::UnknownBinding { .. }
            | Self::TypeNotInDomain { .. }
            | Self::ValueNotInDomain { .. }
            | Self::ValueOutOfRange { .. }
            | Self::UndeclaredIncludeBinding { .. }
            | Self::DuplicateIncludeBinding { .. }
            | Self::UnresolvableIncludeBinding { .. }
            | Self::IncludeBindingMismatch { .. }
            | Self::UnusedParam { .. }
            | Self::RedeclaredParam { .. }
            | Self::PlaceholderOutsidePanic { .. }
            | Self::ConditionSyntax { .. }
            | Self::UndeclaredConditionParam { .. }
            | Self::TypeParamInCondition { .. }
            | Self::OverrideInCondition { .. }
            | Self::DivisionByZero { .. }
            | Self::ConstantCondition { .. }
            | Self::ConditionTypeMismatch { .. }
            | Self::ConditionLiteralMismatch { .. }
            | Self::BoolOrdering { .. }
            | Self::UndeclaredTypeParam { .. }
            | Self::UnknownMatchVariant { .. }
            | Self::DuplicateMatchVariant { .. }
            | Self::NonExhaustiveMatch { .. }
            | Self::UnreachableBranch { .. }
            | Self::UnsatisfiedIncludeContract { .. }
            | Self::PushConstantSlotCollision { .. }
            | Self::InvalidWeslImport { .. }
            | Self::InvalidWeslCondAttr { .. }
            | Self::DeclarationInWeslCondAttr { .. }
            | Self::UnknownDirective { .. }
            | Self::DanglingElse
            | Self::DanglingElif
            | Self::DanglingEndif
            | Self::RepeatedElse
            | Self::ElifAfterElse
            | Self::UnterminatedConditional { .. }
            | Self::DanglingCase
            | Self::DanglingEndMatch
            | Self::CaseAfterElse
            | Self::UnterminatedMatch
            | Self::UnknownInclude { .. }
            | Self::IncludeInsideBlock { .. }
            | Self::ImportInsideBlock { .. }
            | Self::UnterminatedPlaceholder
            | Self::StrayPlaceholderClose
            | Self::EmptyPlaceholder
            | Self::InvalidPlaceholder { .. }
            | Self::UnboundPanicPlaceholder { .. }
            | Self::UnterminatedBlockComment => true,
            Self::MissingTestMatrix { .. }
            | Self::ValueTypeMismatch { .. }
            | Self::BindingKindMismatch { .. }
            | Self::NonFiniteValue { .. }
            | Self::ConflictingDeclaration { .. }
            | Self::ExplicitPanic { .. }
            | Self::AssertionFailed { .. }
            | Self::IncludeCycle { .. }
            | Self::NotARustModule { .. }
            | Self::FieldCollision { .. }
            | Self::ReservedRustName { .. }
            | Self::Io { .. }
            | Self::DuplicateStem { .. }
            | Self::NoSupportedFallback { .. }
            | Self::MissingPortableFallback { .. }
            | Self::DeclarationsMutated { .. } => false,
        }
    }
}

/// Result alias for template operations.
pub type Result<T> = core::result::Result<T, Error>;

#[cfg(test)]
mod tests;
