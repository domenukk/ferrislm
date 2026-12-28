//! Pre-compiled shader template IR (`CompiledTemplate`) and zero-copy span expansion.
//!
//! Compiles a template unit once — parsing frontmatter, checking placeholder/comment/redeclaration
//! and unused-declaration rules, validating match exhaustiveness and duplicates, pre-typing and
//! constant-folding every condition, computing sound monotonic dialect flags, and coalescing
//! consecutive static shader lines into single zero-copy byte spans inside the source buffer.
//!
//! Subsequent expansions skip all parsing, lexing, and per-line scanning, reducing specialization
//! to bound-argument validation, integer/bitset branch dispatch, and contiguous slice copies
//! directly into the caller's output buffer (`expand_into` / `expand_for_into`).

mod compiler;
mod cond;

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex, OnceLock, PoisonError},
};

use compiler::compile_single_unit;
use cond::{CompiledCond, CompiledMatch};

use crate::{
    dialect::{ExpandedShader, PushConstantSlot, TargetDialect, try_lower_dialect_with_slot},
    error::{Error, ErrorKind, ROOT_UNIT, Result},
    header::{Header, IncludeRequirement, source_satisfies_requirement},
    param::{ScalarValue, TypeBinding, WgslType},
    placeholder::{self, render_names},
    scope::{self, Arguments, Caller, Scope},
    synth::{self, Prologue},
    template::Template,
    walk::Site,
    wesl::{WeslValidationMode, validate_wesl_body},
};

/// Default maximum entry count for the process-wide `'static`-source compiled IR cache.
const STATIC_IR_CACHE_CAPACITY: usize = 256;

/// Arrow rendered between include stems when reporting [`ErrorKind::IncludeCycle`].
const CYCLE_ARROW: &str = " -> ";

/// Computes a fast deterministic 64-bit FNV-1a content hash of a root template source and its
/// sorted include map (`md-tmpl::Template::source_hash` parity).
#[must_use]
pub(crate) fn compute_source_hash(
    source: &str,
    includes: &BTreeMap<Cow<'static, str>, Cow<'static, str>>,
) -> u64 {
    let mut h = tmpl_core::hash::Hasher64::new();
    h.write_str(source);
    h.write_u64(includes.len() as u64);
    for (stem, src) in includes {
        h.write_str(stem);
        h.write_str(src);
    }
    h.finish()
}

/// Sound monotonic properties scanned once per unit at compile time to bypass redundant whole-body
/// re-scans on the expansion fast path.
#[derive(Debug, Clone, Copy, Default)]
struct UnitFlags {
    /// Unit contains `import`, `@if`, `@elif`, or `@else` outside comments.
    has_wesl_syntax: bool,
    /// Unit contains a module-scope WESL `import` statement.
    has_wesl_import: bool,
    /// Unit contains `@if`, `@elif`, or `@else` outside comments.
    has_wesl_condcomp: bool,
    /// Unit contains `@elif` or `@else` chain continuations outside comments.
    has_wesl_chain_cont: bool,
    /// Unit contains module-scope `enable`, `requires`, or `diagnostic` directives (may need hoisting).
    has_wgsl_directives: bool,
    /// Unit contains tokens that could synthesize or suppress `enable`/`requires` in the prologue.
    may_touch_extensions: bool,
    /// Unit contains `push_constant` or `immediate` tokens (may require dialect address-space lowering).
    may_have_push_or_immediate: bool,
}

impl UnitFlags {
    const fn merge(&mut self, other: Self) {
        self.has_wesl_syntax |= other.has_wesl_syntax;
        self.has_wesl_import |= other.has_wesl_import;
        self.has_wesl_condcomp |= other.has_wesl_condcomp;
        self.has_wesl_chain_cont |= other.has_wesl_chain_cont;
        self.has_wgsl_directives |= other.has_wgsl_directives;
        self.may_touch_extensions |= other.may_touch_extensions;
        self.may_have_push_or_immediate |= other.may_have_push_or_immediate;
    }

    fn scan(body_only: &str) -> Self {
        let scanned = synth::scan_unit_flags_conservative(body_only);
        Self {
            has_wesl_syntax: scanned.has_wesl_import || scanned.has_wesl_condcomp,
            has_wesl_import: scanned.has_wesl_import,
            has_wesl_condcomp: scanned.has_wesl_condcomp,
            has_wesl_chain_cont: scanned.has_wesl_chain_cont,
            has_wgsl_directives: scanned.has_wgsl_directives,
            may_touch_extensions: scanned.may_touch_extensions,
            may_have_push_or_immediate: scanned.may_have_push_or_immediate,
        }
    }
}

/// One guarded or unguarded conditional/match arm in compiled IR.
#[derive(Debug, Clone)]
struct CondArm {
    line: usize,
    cond: CompiledCond,
    ops: Vec<CompiledOp>,
}

/// One arm of a compiled `//!match` (or inline `//!match X case ...`).
#[derive(Debug, Clone)]
struct MatchArm {
    matcher: CompiledMatch,
    guard: Option<(usize, CompiledCond)>,
    ops: Vec<CompiledOp>,
}

/// Pre-compiled instruction for a single validated template unit.
#[derive(Debug, Clone)]
enum CompiledOp {
    /// Zero-copy slice `unit.source[start..end]` spanning one or more contiguous `\n`-terminated lines.
    StaticSpan { start: usize, end: usize },
    /// Normalized `\n`-terminated text for CRLF lines or trailing lines lacking a final `\n`.
    StaticOwned(Box<str>),
    /// `//!if` / `//!elif*` / `[//!else]` / `//!endif`.
    If {
        arms: Box<[CondArm]>,
        else_ops: Box<[Self]>,
    },
    /// Multi-arm or single-arm `//!match` with optional `&& guard` and optional `//!else`.
    Match {
        arms: Box<[MatchArm]>,
        else_ops: Box<[Self]>,
    },
    /// `//!include "target" [with K = V, ...]`.
    Include {
        line: usize,
        target: Box<str>,
        stem: Box<str>,
        bindings: Box<[(Box<str>, Box<str>)]>,
    },
    /// `//!assert <cond> : "message"`.
    Assert {
        line: usize,
        cond: CompiledCond,
        raw_cond: Box<str>,
        message: Box<str>,
    },
    /// `//!panic "message"`.
    Panic { line: usize, message: Box<str> },
}

/// A single pre-compiled template unit (root or included fragment).
#[derive(Debug)]
struct CompiledUnit {
    source: Cow<'static, str>,
    header: Header,
    ops: Box<[CompiledOp]>,
    flags: UnitFlags,
    /// Relative byte offset within `ops[0]` (`StaticSpan`) where module declarations start.
    fast_preamble_split: Option<usize>,
    /// `true` when all imports/directives live in `ops[0][..fast_preamble_split]` and are unique & ordered.
    preamble_is_canonical: bool,
    /// Unit-agnostic `(line, ErrorKind)` result of `validate_wesl_body` in `FullWgslOrWesl` mode.
    wesl_checked: OnceLock<core::result::Result<(), (usize, ErrorKind)>>,
    /// Byte count of all static shader text in this unit (upper bound excluding includes).
    static_bytes: usize,
}

/// Registered include slot inside a [`CompiledGraph`]; compiled lazily on first active inclusion
/// so unused fragments pay zero cost and inactive-branch errors match `Template::expand`.
#[derive(Debug)]
struct IncludeSlot {
    source: Cow<'static, str>,
    prevalidated_wesl: bool,
    compiled: OnceLock<CompiledUnit>,
}

/// Shared immutable payload behind [`CompiledTemplate`].
#[derive(Debug)]
pub(crate) struct CompiledGraph {
    root_unit: Box<str>,
    root: CompiledUnit,
    includes: BTreeMap<Box<str>, IncludeSlot>,
    known_headers: Arc<BTreeMap<String, Header>>,
    default_dialect: TargetDialect,
    source_hash: u64,
    estimated_bytes: usize,
}

/// A pre-compiled, validated shader template that expands across arbitrary parameter bindings
/// without re-parsing frontmatter, directives, comments, or conditions.
///
/// Cheap to clone (`Arc` internally) and `Send + Sync`, so a single [`CompiledTemplate`] can be
/// stored in a `OnceLock`, asset registry, or [`crate::ReloadCache`] and specialized concurrently
/// across worker threads.
///
/// ```rust
/// use wgsl_tmpl::{CompiledTemplate, Template, WgslType};
///
/// let src = concat!(
///     "/*! ---\n",
///     "name: scale\n",
///     "description: Scale buffer\n",
///     "types:\n",
///     "  - Scalar = enum(f32, f16)\n",
///     "params:\n",
///     "  - BLOCK = u32 enum(64, 128) := 64\n",
///     "--- */\n",
///     "@compute @workgroup_size(BLOCK) fn main() { var x: Scalar; }\n",
/// );
/// let compiled = CompiledTemplate::compile(&Template::new(src))?;
/// let mut buf = String::new();
/// compiled
///     .bind()
///     .define_type("Scalar", WgslType::F32)
///     .define_u32("BLOCK", 128)
///     .expand_into(&mut buf)?;
/// assert!(buf.contains("const BLOCK: u32 = 128u;"));
/// # Ok::<(), wgsl_tmpl::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct CompiledTemplate {
    pub(crate) graph: Arc<CompiledGraph>,
}

impl CompiledTemplate {
    /// Parses, validates, and compiles `template` (root unit plus include header registry) into a
    /// reusable [`CompiledTemplate`].
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] if the root header, directives, condition types, match exhaustiveness,
    /// declaration hygiene, or WESL syntax is invalid.
    pub fn compile(template: &Template) -> Result<Self> {
        Self::compile_unit(ROOT_UNIT, template, template.default_dialect())
    }

    /// Compiles `template` attributing root diagnostics to `root_unit` and validating WESL syntax
    /// when `initial_dialect` targets WGSL or WESL.
    pub(crate) fn compile_unit(
        root_unit: &str,
        template: &Template,
        initial_dialect: TargetDialect,
    ) -> Result<Self> {
        Self::compile_unit_inner(root_unit, template, initial_dialect, false)
    }

    /// Build-script-generated fast constructor for `'static` `include_str!` kernels whose root and
    /// fragment sources were already structurally and WESL-validated by `build_support`.
    #[doc(hidden)]
    pub fn compile_prevalidated_static(
        root_unit: &'static str,
        source: &'static str,
        default_dialect: TargetDialect,
        fragment_groups: &[&'static [(&'static str, &'static str)]],
        sibling_includes: &[(&'static str, &'static str)],
    ) -> Result<Self> {
        let mut tmpl = Template::new(source).with_default_dialect(default_dialect);
        for group in fragment_groups {
            tmpl = tmpl.include_all(group.iter().copied());
        }
        for &(name, src) in sibling_includes {
            tmpl = tmpl.include(name, src);
        }
        Self::compile_unit_inner(root_unit, &tmpl, default_dialect, true)
    }

    fn compile_unit_inner(
        root_unit: &str,
        template: &Template,
        initial_dialect: TargetDialect,
        prevalidated_wesl: bool,
    ) -> Result<Self> {
        let raw_includes = template.raw_includes();
        let source = template.raw_source().clone();
        let source_hash = compute_source_hash(&source, raw_includes);
        let known_headers = crate::key::include_headers(raw_includes);
        let root_header = Header::parse_with_known(root_unit, &source, &known_headers)?;
        let wesl_mode = wesl_mode_for(initial_dialect);
        let root = compile_single_unit(
            root_unit,
            source,
            root_header,
            &known_headers,
            wesl_mode,
            prevalidated_wesl,
        )?;

        let mut include_bytes = 0_usize;
        let mut includes = BTreeMap::new();
        for (stem, inc_src) in raw_includes {
            include_bytes = include_bytes.saturating_add(inc_src.len());
            includes.insert(
                stem.as_ref().into(),
                IncludeSlot {
                    source: inc_src.clone(),
                    prevalidated_wesl,
                    compiled: OnceLock::new(),
                },
            );
        }
        let prologue_allowance = root
            .header
            .declared_names()
            .len()
            .saturating_mul(40)
            .saturating_add(64);
        let estimated_bytes = root
            .static_bytes
            .saturating_add(include_bytes.min(4_096))
            .saturating_add(prologue_allowance);

        Ok(Self {
            graph: Arc::new(CompiledGraph {
                root_unit: root_unit.into(),
                root,
                includes,
                known_headers,
                default_dialect: template.default_dialect(),
                source_hash,
                estimated_bytes,
            }),
        })
    }

    /// Returns the pre-parsed root [`Header`] of this template.
    #[must_use]
    pub fn header(&self) -> &Header {
        &self.graph.root.header
    }

    /// Returns the deterministic 64-bit content hash of the root source and all registered
    /// includes (matching `md-tmpl`'s `source_hash`).
    #[must_use]
    pub fn source_hash(&self) -> u64 {
        self.graph.source_hash
    }

    /// Returns the default [`TargetDialect`] configured when this template was compiled.
    #[must_use]
    pub fn default_dialect(&self) -> TargetDialect {
        self.graph.default_dialect
    }

    /// Starts a lightweight parameter-binding session against this pre-compiled template (zero
    /// `Arc` or source clones).
    #[must_use]
    pub fn bind(&self) -> BoundTemplate<'_> {
        BoundTemplate {
            compiled: self,
            arguments: Arguments::default(),
        }
    }

    /// Expands this pre-compiled template using the bindings currently set on `template` for
    /// `dialect`.
    pub(crate) fn expand_args_for(
        &self,
        root_unit_override: Option<&str>,
        arguments: &Arguments<'_>,
        dialect: TargetDialect,
    ) -> Result<ExpandedShader> {
        let mut out = String::with_capacity(self.graph.estimated_bytes);
        let has_push = self.expand_args_into(root_unit_override, arguments, dialect, &mut out)?;
        Ok(ExpandedShader::from_owned(out, has_push))
    }

    /// Appends the expanded and dialect-lowered shader directly into `out`, leaving `out`
    /// completely unchanged on error. Returns `has_push_constants`.
    pub(crate) fn expand_args_into(
        &self,
        root_unit_override: Option<&str>,
        arguments: &Arguments<'_>,
        dialect: TargetDialect,
        out: &mut String,
    ) -> Result<bool> {
        let base = out.len();
        out.reserve(self.graph.estimated_bytes);
        match self.expand_args_into_inner(root_unit_override, arguments, dialect, out, base) {
            Ok(has_push) => Ok(has_push),
            Err(err) => {
                out.truncate(base);
                Err(err)
            }
        }
    }

    fn expand_args_into_inner(
        &self,
        root_unit_override: Option<&str>,
        arguments: &Arguments<'_>,
        dialect: TargetDialect,
        out: &mut String,
        base: usize,
    ) -> Result<bool> {
        let graph = &*self.graph;
        let root_unit = root_unit_override.unwrap_or(&graph.root_unit);
        let wesl_mode = wesl_mode_for(dialect);
        if wesl_mode == WeslValidationMode::FullWgslOrWesl {
            ensure_unit_wesl_valid(root_unit, &graph.root)?;
        }

        let mut state = ExecState {
            graph,
            wesl_mode,
            prologue: Prologue::default(),
            expanded: BTreeSet::new(),
            expanded_include_stems: Vec::new(),
            in_progress: Vec::new(),
            include_contracts: Vec::new(),
            flags: graph.root.flags,
            included_wesl_syntax: false,
            included_has_preamble: false,
            included_declares_symbols: false,
        };

        let root_scope = scope::bind(
            root_unit,
            &graph.root.header,
            arguments,
            &Caller::Root,
            &mut state.prologue,
        )?;

        // Zero-memmove front-to-back prologue emission when `ops[0]` holds the full preamble
        // and the root requires no `enable`/`requires` synthesis. MSL is excluded because its
        // prologue depends on which constants the expanded body reads.
        if let (Some(&CompiledOp::StaticSpan { start, end }), Some(rel)) =
            (graph.root.ops.first(), graph.root.fast_preamble_split)
            && state.prologue.has_no_extensions()
            && !state.flags.may_touch_extensions
            && dialect != TargetDialect::Msl
        {
            let root_decls = state.prologue.declaration_count();
            let split_at = start.saturating_add(rel);
            out.push_str(graph.root.source.get(start..split_at).unwrap_or(""));
            let pro_start = out.len();
            state.prologue.append_declarations_into(dialect, out);
            let pro_end = out.len();
            out.push_str(graph.root.source.get(split_at..end).unwrap_or(""));
            let tail_ops = graph.root.ops.get(1..).unwrap_or(&[]);
            exec_ops(
                root_unit,
                &graph.root,
                tail_ops,
                &root_scope,
                &mut state,
                out,
            )?;
            if state.included_has_preamble
                || state.prologue.declaration_count() != root_decls
                || !state.prologue.has_no_extensions()
                || state.flags.may_touch_extensions
            {
                out.replace_range(pro_start..pro_end, "");
                let full_pro = {
                    let body_slice = out.get(base..).unwrap_or("");
                    state.prologue.render_for_dialect_fast(
                        body_slice,
                        dialect,
                        state.flags.may_touch_extensions,
                    )
                };
                synth::splice_prologue_from(out, base, &full_pro);
            }
        } else {
            exec_ops(
                root_unit,
                &graph.root,
                &graph.root.ops,
                &root_scope,
                &mut state,
                out,
            )?;
            let prologue = {
                let body_slice = out.get(base..).unwrap_or("");
                state.prologue.render_for_dialect_fast(
                    body_slice,
                    dialect,
                    state.flags.may_touch_extensions,
                )
            };
            synth::splice_prologue_from(out, base, &prologue);
        }

        let needs_merged_wesl_recheck = state.included_wesl_syntax
            || state.flags.has_wesl_chain_cont
            || (state.flags.has_wesl_condcomp && state.included_declares_symbols);
        if wesl_mode == WeslValidationMode::FullWgslOrWesl && needs_merged_wesl_recheck {
            let body_slice = out.get(base..).unwrap_or("");
            let merged_header = build_merged_wesl_header(graph, &state.expanded_include_stems);
            validate_wesl_body(root_unit, body_slice, &merged_header, wesl_mode)?;
        }

        if !state.include_contracts.is_empty() {
            let body_slice = out.get(base..).unwrap_or("");
            for (unit_name, line, target, reqs) in &state.include_contracts {
                for req in reqs {
                    if !source_satisfies_requirement(body_slice, req) {
                        return Err(Error::new(
                            unit_name.clone(),
                            *line,
                            ErrorKind::UnsatisfiedIncludeContract {
                                include: target.clone(),
                                requirement: req.describe(),
                            },
                        ));
                    }
                }
            }
        }

        // Fast zero-allocation in-place completion whenever the dialect requires no rewriting!
        let can_keep_in_place = match dialect {
            TargetDialect::Vulkan | TargetDialect::WebGpu => {
                !state.flags.has_wesl_import
                    && (!state.flags.has_wgsl_directives
                        || (graph.root.preamble_is_canonical
                            && !state.included_has_preamble
                            && state.prologue.has_no_extensions()))
                    && !state.flags.may_have_push_or_immediate
            }
            TargetDialect::Wesl => {
                !state.flags.may_have_push_or_immediate
                    && graph.root.preamble_is_canonical
                    && !state.included_has_preamble
                    && state.prologue.has_no_extensions()
            }
            TargetDialect::Msl | TargetDialect::Glsl => true,
        };
        if can_keep_in_place {
            let has_push = match dialect {
                TargetDialect::Vulkan | TargetDialect::WebGpu | TargetDialect::Wesl => false,
                TargetDialect::Msl => {
                    crate::dialect::has_msl_push_constant_buffer(out.get(base..).unwrap_or(""))
                }
                TargetDialect::Glsl => {
                    crate::dialect::has_glsl_push_constant(out.get(base..).unwrap_or(""))
                }
            };
            return Ok(has_push);
        }

        let raw_body = if base == 0 {
            core::mem::take(out)
        } else {
            out.split_off(base)
        };
        if dialect == TargetDialect::Wesl && !state.flags.may_have_push_or_immediate {
            let canonical = crate::wesl::canonicalize_wesl_module_owned(raw_body);
            if base == 0 {
                *out = canonical;
            } else {
                out.push_str(&canonical);
            }
            return Ok(false);
        }
        let slot = graph
            .root
            .header
            .webgpu_push_slot
            .unwrap_or(PushConstantSlot::DEFAULT_WEBGPU);
        let lowered = try_lower_dialect_with_slot(root_unit, raw_body, dialect, slot)?;
        let has_push = lowered.has_push_constants;
        if base == 0 {
            *out = lowered.into_string();
        } else {
            out.push_str(lowered.as_str());
        }
        Ok(has_push)
    }
}

/// Lightweight borrowed parameter binder produced by [`CompiledTemplate::bind`].
#[derive(Debug, Clone)]
pub struct BoundTemplate<'a> {
    compiled: &'a CompiledTemplate,
    arguments: Arguments<'a>,
}

impl<'a> BoundTemplate<'a> {
    /// Binds a `types:` declaration to a built-in [`WgslType`].
    #[must_use]
    pub fn define_type(mut self, name: &'a str, ty: WgslType) -> Self {
        let key = Cow::Borrowed(name);
        self.arguments.struct_types.remove(&key);
        self.arguments.types.insert(key, ty);
        self
    }

    /// Binds a `types:` declaration to a user-defined `struct` variant name.
    #[must_use]
    pub fn define_struct_type(mut self, name: &'a str, struct_name: &'a str) -> Self {
        let key = Cow::Borrowed(name);
        self.arguments.types.remove(&key);
        self.arguments
            .struct_types
            .insert(key, Cow::Borrowed(struct_name));
        self
    }

    /// Binds a `types:` declaration to any [`TypeBinding`].
    #[must_use]
    pub fn define_type_binding(mut self, name: &'a str, binding: TypeBinding) -> Self {
        let key = Cow::Borrowed(name);
        match binding {
            TypeBinding::Builtin(ty) => {
                self.arguments.struct_types.remove(&key);
                self.arguments.types.insert(key, ty);
            }
            TypeBinding::Struct(st) => {
                self.arguments.types.remove(&key);
                self.arguments.struct_types.insert(key, Cow::Owned(st));
            }
        }
        self
    }

    /// Binds a `u32` parameter.
    #[must_use]
    pub fn define_u32(self, name: &'a str, value: u32) -> Self {
        self.define_scalar(name, ScalarValue::U32(value))
    }

    /// Binds an `i32` parameter.
    #[must_use]
    pub fn define_i32(self, name: &'a str, value: i32) -> Self {
        self.define_scalar(name, ScalarValue::I32(value))
    }

    /// Binds an `f32` parameter.
    #[must_use]
    pub fn define_f32(self, name: &'a str, value: f32) -> Self {
        self.define_scalar(name, ScalarValue::F32(value))
    }

    /// Binds an `f16` parameter.
    #[must_use]
    pub fn define_f16(self, name: &'a str, value: f32) -> Self {
        self.define_scalar(name, ScalarValue::F16(value))
    }

    /// Binds a `bool` parameter.
    #[must_use]
    pub fn define_bool(self, name: &'a str, value: bool) -> Self {
        self.define_scalar(name, ScalarValue::Bool(value))
    }

    /// Binds a symbolic `enum(...)` parameter by variant name.
    #[must_use]
    pub fn define_enum(mut self, name: &'a str, variant: &'a str) -> Self {
        let key = Cow::Borrowed(name);
        self.arguments.values.remove(&key);
        self.arguments.enums.insert(key, Cow::Borrowed(variant));
        self
    }

    /// Binds every entry from a [`crate::header::TestPoint`].
    #[must_use]
    pub fn bind_test_point(mut self, point: &'a crate::header::TestPoint) -> Self {
        for (name, &ty) in &point.types {
            self = self.define_type(name, ty);
        }
        for (name, st) in &point.struct_types {
            self = self.define_struct_type(name, st);
        }
        for (name, &val) in &point.params {
            if let Some(var_name) = point.enums.get(name) {
                self = self.define_enum(name, var_name);
            } else {
                self = self.define_scalar(name, val);
            }
        }
        self
    }

    fn define_scalar(mut self, name: &'a str, value: ScalarValue) -> Self {
        let key = Cow::Borrowed(name);
        self.arguments.enums.remove(&key);
        self.arguments.values.insert(key, value);
        self
    }

    /// Expands the template for its configured [`CompiledTemplate::default_dialect`].
    ///
    /// # Errors
    ///
    /// As [`Template::expand`].
    pub fn expand(&self) -> Result<String> {
        self.expand_for(self.compiled.default_dialect())
            .map(ExpandedShader::into_string)
    }

    /// Expands and lowers the template for `dialect`.
    ///
    /// # Errors
    ///
    /// As [`Template::expand_for`].
    pub fn expand_for(&self, dialect: TargetDialect) -> Result<ExpandedShader> {
        self.compiled
            .expand_args_for(None, &self.arguments, dialect)
    }

    /// Appends the expanded template directly into `out` (reusing `out`'s heap capacity with zero
    /// intermediate `String` allocation on clean WGSL/MSL/GLSL shaders). Leaves `out` unchanged on
    /// error.
    ///
    /// # Errors
    ///
    /// As [`Template::expand`].
    pub fn expand_into(&self, out: &mut String) -> Result<()> {
        self.expand_for_into(self.compiled.default_dialect(), out)
    }

    /// Appends the template expanded for `dialect` directly into `out`, leaving `out` unchanged on
    /// error.
    ///
    /// # Errors
    ///
    /// As [`Template::expand_for`].
    pub fn expand_for_into(&self, dialect: TargetDialect, out: &mut String) -> Result<()> {
        let _has_push = self
            .compiled
            .expand_args_into(None, &self.arguments, dialect, out)?;
        Ok(())
    }
}

// ----------------------------------------------------------------- `'static` IR memoization --

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct StaticIrKey {
    src_ptr: usize,
    src_len: usize,
    inc_digest: u128,
    default_dialect: TargetDialect,
}

struct StaticIrLru {
    entries: BTreeMap<StaticIrKey, (CompiledTemplate, u64)>,
    clock: u64,
}

impl StaticIrLru {
    const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            clock: 0,
        }
    }

    fn get(&mut self, key: &StaticIrKey) -> Option<CompiledTemplate> {
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;
        let (compiled, last) = self.entries.get_mut(key)?;
        *last = tick;
        Some(compiled.clone())
    }

    fn insert(&mut self, key: StaticIrKey, compiled: CompiledTemplate) {
        if self.entries.len() >= STATIC_IR_CACHE_CAPACITY
            && !self.entries.contains_key(&key)
            && let Some((&oldest_key, _)) = self.entries.iter().min_by_key(|(_, (_, t))| *t)
        {
            self.entries.remove(&oldest_key);
        }
        self.clock = self.clock.wrapping_add(1);
        self.entries.insert(key, (compiled, self.clock));
    }
}

fn static_ir_cache() -> &'static Mutex<StaticIrLru> {
    static CACHE: OnceLock<Mutex<StaticIrLru>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(StaticIrLru::new()))
}

/// Returns a memoized [`CompiledTemplate`] when `template` borrows `'static` `include_str!` root
/// and include sources (true for every build-script-generated `Params` call), or compiles directly
/// when any source is runtime-owned (`Cow::Owned`).
pub(crate) fn compile_or_get_cached(
    root_unit: &str,
    template: &Template,
    dialect: TargetDialect,
) -> Result<CompiledTemplate> {
    let Cow::Borrowed(root_str) = template.raw_source() else {
        return CompiledTemplate::compile_unit(root_unit, template, dialect);
    };
    let mut all_static = true;
    let mut h1 = tmpl_core::hash::Hasher64::new();
    let mut h2 = tmpl_core::hash::Hasher128::new();
    h1.write_u64(template.raw_includes().len() as u64);
    for (stem, src) in template.raw_includes() {
        let (Cow::Borrowed(sk), Cow::Borrowed(sv)) = (stem, src) else {
            all_static = false;
            break;
        };
        h1.write_str(sk);
        h1.write_u64(sv.as_ptr() as usize as u64);
        h1.write_u64(sv.len() as u64);
        h2.write_u64(sk.as_ptr() as usize as u64);
        h2.write_u64(sv.as_ptr() as usize as u64);
        h2.write_u64(sv.len() as u64);
    }
    if !all_static {
        return CompiledTemplate::compile_unit(root_unit, template, dialect);
    }
    let key = StaticIrKey {
        src_ptr: root_str.as_ptr() as usize,
        src_len: root_str.len(),
        inc_digest: (u128::from(h1.finish()) << 64) ^ h2.finish(),
        default_dialect: template.default_dialect(),
    };
    {
        let mut guard = static_ir_cache()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = guard.get(&key) {
            return Ok(hit);
        }
    }
    let compiled = CompiledTemplate::compile_unit(root_unit, template, dialect)?;
    {
        let mut guard = static_ir_cache()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.insert(key, compiled.clone());
    }
    Ok(compiled)
}

// ----------------------------------------------------------------- Execution engine --

struct ExecState<'g> {
    graph: &'g CompiledGraph,
    wesl_mode: WeslValidationMode,
    prologue: Prologue,
    expanded: BTreeSet<(&'g str, String)>,
    expanded_include_stems: Vec<&'g str>,
    in_progress: Vec<&'g str>,
    include_contracts: Vec<(String, usize, String, Vec<IncludeRequirement>)>,
    flags: UnitFlags,
    included_wesl_syntax: bool,
    included_has_preamble: bool,
    included_declares_symbols: bool,
}

fn exec_ops(
    unit_name: &str,
    unit: &CompiledUnit,
    ops: &[CompiledOp],
    scope: &Scope<'_>,
    state: &mut ExecState<'_>,
    out: &mut String,
) -> Result<()> {
    let src = unit.source.as_ref();
    for op in ops {
        match op {
            CompiledOp::StaticSpan { start, end } => {
                if let Some(slice) = src.get(*start..*end) {
                    out.push_str(slice);
                }
            }
            CompiledOp::StaticOwned(text) => out.push_str(text),
            CompiledOp::If { arms, else_ops } => {
                let mut taken = false;
                for arm in arms {
                    let held = arm
                        .cond
                        .eval_bool(scope)
                        .map_err(|kind| Error::new(unit_name, arm.line, kind))?;
                    if held {
                        exec_ops(unit_name, unit, &arm.ops, scope, state, out)?;
                        taken = true;
                        break;
                    }
                }
                if !taken && !else_ops.is_empty() {
                    exec_ops(unit_name, unit, else_ops, scope, state, out)?;
                }
            }
            CompiledOp::Match { arms, else_ops } => {
                let mut taken = false;
                for arm in arms {
                    if !arm.matcher.eval(scope) {
                        continue;
                    }
                    if let Some((gline, ref gcond)) = arm.guard {
                        let gheld = gcond
                            .eval_bool(scope)
                            .map_err(|kind| Error::new(unit_name, gline, kind))?;
                        if !gheld {
                            continue;
                        }
                    }
                    exec_ops(unit_name, unit, &arm.ops, scope, state, out)?;
                    taken = true;
                    break;
                }
                if !taken && !else_ops.is_empty() {
                    exec_ops(unit_name, unit, else_ops, scope, state, out)?;
                }
            }
            CompiledOp::Include {
                line,
                target,
                stem,
                bindings,
            } => {
                let at = Site {
                    unit: unit_name,
                    line: *line,
                };
                exec_include(at, target, stem, bindings, scope, state, out)?;
            }
            CompiledOp::Assert {
                line,
                cond,
                raw_cond,
                message,
            } => {
                let held = cond
                    .eval_bool(scope)
                    .map_err(|kind| Error::new(unit_name, *line, kind))?;
                if !held {
                    let rendered =
                        placeholder::interpolate(unit_name, *line, message, &scope.panic_values())?;
                    return Err(Error::new(
                        unit_name,
                        *line,
                        ErrorKind::AssertionFailed {
                            condition: raw_cond.to_string(),
                            message: rendered,
                        },
                    ));
                }
            }
            CompiledOp::Panic { line, message } => {
                let rendered =
                    placeholder::interpolate(unit_name, *line, message, &scope.panic_values())?;
                return Err(Error::new(
                    unit_name,
                    *line,
                    ErrorKind::ExplicitPanic { message: rendered },
                ));
            }
        }
    }
    Ok(())
}

fn exec_include<'g>(
    at: Site<'_>,
    target: &str,
    stem: &str,
    bindings: &[(Box<str>, Box<str>)],
    parent: &Scope<'_>,
    state: &mut ExecState<'g>,
    out: &mut String,
) -> Result<()> {
    let Some((stem_key, slot)) = state.graph.includes.get_key_value(stem) else {
        let available = render_names(state.graph.includes.keys().map(Box::as_ref));
        return Err(at.error(ErrorKind::UnknownInclude {
            name: target.to_owned(),
            available,
        }));
    };
    let stem_ref: &'g str = stem_key.as_ref();
    if state.in_progress.contains(&stem_ref) {
        let chain = state
            .in_progress
            .iter()
            .copied()
            .chain(core::iter::once(stem_ref))
            .collect::<Vec<_>>()
            .join(CYCLE_ARROW);
        return Err(at.error(ErrorKind::IncludeCycle { chain }));
    }

    // Retrieve already-compiled fragment, or compile it once on first use (checking binding errors
    // in exact `Template::expand` order before compiling the fragment body).
    let caller = Caller::Include {
        unit: at.unit,
        line: at.line,
        target,
    };
    if let Some(frag_unit) = slot.compiled.get() {
        return run_compiled_include(
            IncludeCall {
                at,
                target,
                stem_ref,
                frag_unit,
                bindings,
            },
            parent,
            &caller,
            state,
            out,
        );
    }

    let frag_header = match state.graph.known_headers.get(stem_ref) {
        Some(h) => h.clone(),
        None => Header::parse_with_known(target, &slot.source, &state.graph.known_headers)?,
    };
    // Validate bindings & full scope::bind (including MissingBinding) before compiling the
    // fragment body so error ordering matches `Template::expand` verbatim.
    let precheck_args = resolve_include_args(at, target, &frag_header, bindings, parent, &caller)?;
    let mut probe_prologue = state.prologue.clone();
    let _probe_scope = scope::bind(
        target,
        &frag_header,
        &precheck_args,
        &caller,
        &mut probe_prologue,
    )?;
    let compiled_frag = compile_single_unit(
        target,
        slot.source.clone(),
        frag_header,
        &state.graph.known_headers,
        state.wesl_mode,
        slot.prevalidated_wesl,
    )?;
    let frag_unit = slot.compiled.get_or_init(|| compiled_frag);
    run_compiled_include(
        IncludeCall {
            at,
            target,
            stem_ref,
            frag_unit,
            bindings,
        },
        parent,
        &caller,
        state,
        out,
    )
}

#[derive(Clone, Copy)]
struct IncludeCall<'a, 'g> {
    at: Site<'a>,
    target: &'a str,
    stem_ref: &'g str,
    frag_unit: &'g CompiledUnit,
    bindings: &'a [(Box<str>, Box<str>)],
}

fn run_compiled_include<'g>(
    call: IncludeCall<'_, 'g>,
    parent: &Scope<'_>,
    caller: &Caller<'_>,
    state: &mut ExecState<'g>,
    out: &mut String,
) -> Result<()> {
    let IncludeCall {
        at,
        target,
        stem_ref,
        frag_unit,
        bindings,
    } = call;
    let args = resolve_include_args(at, target, &frag_unit.header, bindings, parent, caller)?;
    let scope = scope::bind(
        target,
        &frag_unit.header,
        &args,
        caller,
        &mut state.prologue,
    )?;
    if !frag_unit.header.requires.is_empty() {
        state.include_contracts.push((
            at.unit.to_owned(),
            at.line,
            target.to_owned(),
            frag_unit.header.requires.clone(),
        ));
    }
    if !state.expanded.insert((stem_ref, scope.signature())) {
        return Ok(());
    }
    if state.wesl_mode == WeslValidationMode::FullWgslOrWesl {
        ensure_unit_wesl_valid(target, frag_unit)?;
    }
    state.flags.merge(frag_unit.flags);
    state.included_wesl_syntax |= frag_unit.flags.has_wesl_syntax;
    state.included_has_preamble |=
        frag_unit.flags.has_wesl_import || frag_unit.flags.has_wgsl_directives;
    let fh = &frag_unit.header;
    state.included_declares_symbols |= !fh.types.is_empty()
        || !fh.enums.is_empty()
        || !fh.consts.is_empty()
        || !fh.params.is_empty()
        || !fh.overrides.is_empty();
    state.expanded_include_stems.push(stem_ref);
    state.in_progress.push(stem_ref);
    let res = exec_ops(target, frag_unit, &frag_unit.ops, &scope, state, out);
    state.in_progress.pop();
    res
}

fn resolve_include_args<'a>(
    at: Site<'_>,
    target: &str,
    frag_header: &Header,
    bindings: &'a [(Box<str>, Box<str>)],
    parent: &Scope<'_>,
    caller: &Caller<'_>,
) -> Result<Arguments<'a>> {
    let mut arguments = Arguments::default();
    for (idx, (param, value)) in bindings.iter().enumerate() {
        if bindings
            .get(..idx)
            .is_some_and(|prev| prev.iter().any(|(seen, _)| seen == param))
        {
            return Err(at.error(ErrorKind::DuplicateIncludeBinding {
                include: target.to_owned(),
                param: param.to_string(),
            }));
        }
        let resolved =
            scope::resolve_include_argument(frag_header, parent, caller, target, param, value)?;
        arguments.insert(param.as_ref(), resolved);
    }
    Ok(arguments)
}

fn ensure_unit_wesl_valid(unit_name: &str, unit: &CompiledUnit) -> Result<()> {
    let cached = unit.wesl_checked.get_or_init(|| {
        validate_wesl_body(
            unit_name,
            &unit.source,
            &unit.header,
            WeslValidationMode::FullWgslOrWesl,
        )
        .map_err(|err| (err.line(), err.kind().clone()))
    });
    match cached {
        Ok(()) => Ok(()),
        Err((line, kind)) => Err(Error::new(unit_name, *line, kind.clone())),
    }
}

fn build_merged_wesl_header(graph: &CompiledGraph, include_stems: &[&str]) -> Header {
    let rh = &graph.root.header;
    let mut merged = Header {
        types: rh.types.clone(),
        enums: rh.enums.clone(),
        consts: rh.consts.clone(),
        params: rh.params.clone(),
        overrides: rh.overrides.clone(),
        end_line: 0,
        ..Header::default()
    };
    for &stem in include_stems {
        if let Some(slot) = graph.includes.get(stem)
            && let Some(fu) = slot.compiled.get()
        {
            let fh = &fu.header;
            for (k, v) in &fh.types {
                merged.types.entry(k.clone()).or_insert_with(|| v.clone());
            }
            for (k, v) in &fh.enums {
                merged.enums.entry(k.clone()).or_insert_with(|| v.clone());
            }
            for (k, v) in &fh.consts {
                merged.consts.entry(k.clone()).or_insert_with(|| v.clone());
            }
            for (k, v) in &fh.params {
                merged.params.entry(k.clone()).or_insert_with(|| v.clone());
            }
            for (k, v) in &fh.overrides {
                merged
                    .overrides
                    .entry(k.clone())
                    .or_insert_with(|| v.clone());
            }
        }
    }
    merged
}

const fn wesl_mode_for(dialect: TargetDialect) -> WeslValidationMode {
    match dialect {
        TargetDialect::Vulkan | TargetDialect::WebGpu | TargetDialect::Wesl => {
            WeslValidationMode::FullWgslOrWesl
        }
        TargetDialect::Msl | TargetDialect::Glsl => WeslValidationMode::Disabled,
    }
}
