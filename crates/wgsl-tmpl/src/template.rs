//! Shader templating: composition, conditionals, exhaustive type dispatch, and lowering.
//!
//! WGSL has no preprocessor and no module system, so sharing code between shaders means
//! either duplicating it or gluing strings together by hand. [`Template`] does the gluing
//! — but it does it through *declarations*, not substitution: a template states what it is
//! parameterised over, the caller binds those parameters with typed setters, and each
//! parameter is emitted as a native WGSL `alias` or `const` that the shader body uses like
//! any other identifier.
//!
//! What that buys, in the four ways a parameter can be got wrong:
//!
//! | Mistake | Caught at compile time (`Params`) | Caught at `Template::expand` |
//! | :------ | :-------------------------------- | :----------------------------- |
//! | a parameter nobody passed | `rustc` (`ParamsBuilder` typestate) | [`crate::ErrorKind::MissingBinding`] |
//! | a parameter nothing declares | `rustc` (no such field / setter) | [`crate::ErrorKind::UnknownBinding`] |
//! | a parameter of the wrong type | `rustc` (field type / domain `enum`) | [`crate::ErrorKind::BindingKindMismatch`], [`crate::ErrorKind::ValueTypeMismatch`], [`crate::ErrorKind::TypeNotInDomain`] |
//! | a parameter nothing uses | `build.rs` (`validate_source`) | [`crate::ErrorKind::UnusedParam`] |
//!
//! ```rust
//! use wgsl_tmpl::{Template, WgslType};
//!
//! let src = concat!(
//!     "/*! ---\n",
//!     "name: example\n",
//!     "description: test\n",
//!     "types:\n",
//!     "  - Scalar = enum(f32, f16)\n",
//!     "--- */\n",
//!     "alias T = Scalar;\n",
//! );
//! let wgsl = Template::new(src)
//!     .define_type("Scalar", WgslType::F32)
//!     .expand()
//!     .unwrap();
//! assert!(wgsl.contains("alias Scalar = f32;"));
//! ```

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};

use crate::{
    condition::Condition,
    dialect::{
        ExpandedShader, PrecompiledPoint, PushConstantSlot, TargetDialect,
        try_lower_dialect_with_slot,
    },
    error::{ErrorKind, ROOT_UNIT, Result},
    header::{Header, include_stem},
    param::{ScalarValue, WgslType},
    placeholder::{self, render_names},
    scope::{self, Arguments, Caller, Scope},
    synth::{self, Prologue},
    walk::{Site, Visitor, walk},
    wesl::WeslValidationMode,
};

/// Text a template holds: borrowed when it is embedded with `include_str!`, owned when
/// it was produced at run time.
type Text = Cow<'static, str>;

/// A composable WGSL source with includes, conditionals, and typed declarations.
///
/// Sources are held by reference whenever they are `'static` — the generated
/// `Params::template` embeds every shader with `include_str!` — so building a template
/// copies no shader text.
///
/// See the [crate documentation](crate) for the directive table and an example.
#[derive(Debug, Clone, Default)]
pub struct Template {
    source: Text,
    /// Registered fragments, keyed by stem.
    includes: BTreeMap<Text, Text>,
    arguments: Arguments<'static>,
    /// Native default [`TargetDialect`] used by [`Self::expand`] (`TargetDialect::Vulkan` unless overridden).
    default_dialect: TargetDialect,
    /// Optional build-time pre-expanded shader sources when constructed from a `TEST_MATRIX` point.
    precompiled: Option<PrecompiledPoint>,
}

impl Template {
    /// Starts a template from the shader's entry point source.
    #[must_use]
    pub fn new(source: impl Into<Text>) -> Self {
        Self {
            source: source.into(),
            ..Self::default()
        }
    }

    /// Loads a shader template file (`.tmpl.{wgsl,wesl,metal,glsl}`) from disk for runtime
    /// expansion or live hot-reload with `Params::validate_template` / `Params::expand_reloaded`.
    ///
    /// Automatically configures [`Self::default_dialect`] from the file extension and validates
    /// that the frontmatter `name:` matches the file stem.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::NotATemplate`] if `path` does not carry a `.tmpl.*` extension,
    /// [`ErrorKind::Io`] if reading fails, [`ErrorKind::MissingHeader`] or
    /// [`ErrorKind::NameMismatch`] if frontmatter metadata is invalid, or any header syntax error.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let Some(lang) = crate::header::source_language(file_name) else {
            return Err(crate::error::Error::new(
                path.display().to_string(),
                1,
                ErrorKind::NotATemplate,
            ));
        };
        let content = std::fs::read_to_string(path).map_err(|err| {
            crate::error::Error::new(
                path.display().to_string(),
                0,
                ErrorKind::Io {
                    message: format!("failed to read `{}`: {err}", path.display()),
                },
            )
        })?;
        let end = crate::header::frontmatter_end_line(&content);
        if end == 0 {
            drop(Header::parse(file_name, &content)?);
            return Err(crate::error::Error::new(
                file_name,
                1,
                ErrorKind::MissingHeader,
            ));
        }
        let expected_stem = include_stem(file_name);
        if crate::header::extract_header_type_ref_stems(&content, end).is_empty() {
            let hdr = Header::parse(file_name, &content)?;
            match hdr.name() {
                Some(declared) if declared == expected_stem => {}
                Some(declared) => {
                    return Err(crate::error::Error::new(
                        file_name,
                        1,
                        ErrorKind::NameMismatch {
                            declared: declared.to_owned(),
                            expected: expected_stem.to_owned(),
                        },
                    ));
                }
                None => {
                    return Err(crate::error::Error::new(
                        file_name,
                        1,
                        ErrorKind::MissingHeader,
                    ));
                }
            }
        } else {
            match crate::header::extract_raw_header_name(&content, end) {
                Some(declared) if declared == expected_stem => {}
                Some(declared) => {
                    return Err(crate::error::Error::new(
                        file_name,
                        1,
                        ErrorKind::NameMismatch {
                            declared,
                            expected: expected_stem.to_owned(),
                        },
                    ));
                }
                None => {
                    return Err(crate::error::Error::new(
                        file_name,
                        1,
                        ErrorKind::MissingMetadata {
                            key: "name".to_owned(),
                        },
                    ));
                }
            }
        }
        Ok(Self::new(content).with_default_dialect(lang.default_dialect()))
    }

    /// Recursively loads every `.tmpl.*` template under `dir` as an available `//!include`
    /// fragment (useful when live-reloading multi-file shader directories from disk).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::Io`] if walking or reading `dir` fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn with_include_dir(mut self, dir: impl AsRef<std::path::Path>) -> Result<Self> {
        fn collect(dir: &std::path::Path, out: &mut Vec<(String, String)>) -> Result<()> {
            let entries = std::fs::read_dir(dir).map_err(|err| {
                crate::error::Error::new(
                    dir.display().to_string(),
                    0,
                    ErrorKind::Io {
                        message: format!("failed to read include dir `{}`: {err}", dir.display()),
                    },
                )
            })?;
            let mut paths: Vec<std::path::PathBuf> = Vec::new();
            for entry in entries {
                match entry {
                    Ok(d) => paths.push(d.path()),
                    Err(err) => {
                        tracing::debug!(
                            "wgsl-tmpl: skipping unreadable dir entry in `{}`: {err}",
                            dir.display()
                        );
                    }
                }
            }
            paths.sort();
            for p in paths {
                let ft = match std::fs::symlink_metadata(&p) {
                    Ok(m) => m.file_type(),
                    Err(err) => {
                        tracing::debug!(
                            "wgsl-tmpl: skipping `{}` metadata error: {err}",
                            p.display()
                        );
                        continue;
                    }
                };
                if ft.is_symlink() {
                    continue;
                }
                if ft.is_dir() {
                    collect(&p, out)?;
                } else if let Some(fname) = p.file_name().and_then(|n| n.to_str())
                    && crate::header::source_language(fname).is_some()
                {
                    let src = std::fs::read_to_string(&p).map_err(|err| {
                        crate::error::Error::new(
                            p.display().to_string(),
                            0,
                            ErrorKind::Io {
                                message: format!("failed to read `{}`: {err}", p.display()),
                            },
                        )
                    })?;
                    out.push((include_stem(fname).to_owned(), src));
                }
            }
            Ok(())
        }
        let mut loaded = Vec::new();
        collect(dir.as_ref(), &mut loaded)?;
        for (stem, src) in loaded {
            self = self.include(stem, src);
        }
        Ok(self)
    }

    /// Parses and returns this template's [`Header`], resolving any cross-template references
    /// against already-registered `//!include` sources.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`](crate::Error) if the frontmatter block is malformed.
    pub fn parse_header(&self) -> Result<Header> {
        let known = crate::key::include_headers(&self.includes);
        Header::parse_with_known(ROOT_UNIT, &self.source, &known)
    }

    /// Verifies that `self` preserves the compile-time `types:`, `params:`, and `overrides:`
    /// contract of `expected` and passes full structural validation (used by hot-reload).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::DeclarationsMutated`] if declarations were added, removed, or retyped,
    /// or any structural error detected by [`crate::validate_source`].
    pub fn validate_against(&self, expected: &Self) -> Result<()> {
        let dialect_family = |d: TargetDialect| match d {
            TargetDialect::Vulkan | TargetDialect::WebGpu => 0_u8,
            TargetDialect::Wesl => 1_u8,
            TargetDialect::Msl => 2_u8,
            TargetDialect::Glsl => 3_u8,
        };
        if dialect_family(self.default_dialect) != dialect_family(expected.default_dialect) {
            return Err(crate::error::Error::new(
                ROOT_UNIT,
                1,
                ErrorKind::DeclarationsMutated {
                    details: format!(
                        "template dialect changed from `{:?}` to `{:?}`",
                        expected.default_dialect, self.default_dialect
                    ),
                },
            ));
        }
        let exp_header = expected.parse_header()?;
        let got_header = self.parse_header()?;
        if got_header.metadata.is_none() {
            return Err(crate::error::Error::new(
                ROOT_UNIT,
                1,
                ErrorKind::MissingHeader,
            ));
        }
        got_header.validate_contract_against(&exp_header)?;
        let ext = match self.default_dialect {
            TargetDialect::Vulkan | TargetDialect::WebGpu => crate::header::TMPL_WGSL_EXTENSION,
            TargetDialect::Wesl => crate::header::TMPL_WESL_EXTENSION,
            TargetDialect::Msl => crate::header::TMPL_METAL_EXTENSION,
            TargetDialect::Glsl => crate::header::TMPL_GLSL_EXTENSION,
        };
        let stem = exp_header
            .name()
            .or_else(|| got_header.name())
            .unwrap_or("shader");
        let unit_name = format!("{stem}{ext}");
        let known = crate::validate::KnownFragments::parse(
            self.includes.iter().map(|(k, v)| (k.as_ref(), v.as_ref())),
        )?;
        crate::validate::validate_parsed_source(&unit_name, &self.source, &got_header, &known)?;
        for frag_stem in known.reachable_stems(&self.source, got_header.end_line) {
            if let (Some(frag_src), Some(frag_hdr)) =
                (self.includes.get(frag_stem.as_str()), known.get(&frag_stem))
            {
                let frag_unit = format!("{frag_stem}{ext}");
                crate::validate::validate_parsed_source(&frag_unit, frag_src, frag_hdr, &known)?;
            }
        }
        Ok(())
    }

    /// Returns the raw template source string before expansion.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The root source with its ownership, for identity hashing.
    pub(crate) const fn source_text(&self) -> &Text {
        &self.source
    }

    /// Registered includes keyed by stem, for identity hashing and header memoization.
    pub(crate) const fn include_texts(&self) -> &BTreeMap<Text, Text> {
        &self.includes
    }

    /// Bound type and value parameters, for identity hashing.
    pub(crate) const fn argument_bindings(&self) -> &Arguments<'static> {
        &self.arguments
    }

    /// The attached build-time precompiled point, if any.
    pub(crate) const fn precompiled_point(&self) -> Option<&PrecompiledPoint> {
        self.precompiled.as_ref()
    }

    /// Sets the native default [`TargetDialect`] used when [`Self::expand`] is called.
    #[must_use]
    pub const fn with_default_dialect(mut self, dialect: TargetDialect) -> Self {
        self.default_dialect = dialect;
        self
    }

    /// Returns the native default [`TargetDialect`] configured on this template.
    #[must_use]
    pub const fn default_dialect(&self) -> TargetDialect {
        self.default_dialect
    }

    /// Attaches build-time pre-expanded [`PrecompiledPoint`] sources to this template.
    ///
    /// Any subsequent call to [`Self::include`], [`Self::define_type`], or `define_*`
    /// invalidates the precompiled cache so dynamic overrides re-run expansion.
    #[must_use]
    pub const fn with_precompiled(mut self, precompiled: PrecompiledPoint) -> Self {
        self.precompiled = Some(precompiled);
        self
    }

    /// Returns the build-time pre-expanded static source and `has_push_constants` flag for
    /// `dialect` when this template matches a `TEST_MATRIX` point without runtime overrides.
    #[must_use]
    pub const fn precompiled_for(&self, dialect: TargetDialect) -> Option<(&'static str, bool)> {
        let Some(pre) = self.precompiled else {
            return None;
        };
        match dialect {
            TargetDialect::Vulkan => {
                if pre.vulkan_source.is_empty() {
                    None
                } else {
                    Some((pre.vulkan_source, pre.has_push_constants))
                }
            }
            TargetDialect::WebGpu => {
                if pre.webgpu_source.is_empty() {
                    None
                } else {
                    Some((pre.webgpu_source, pre.has_push_constants))
                }
            }
            TargetDialect::Wesl => match pre.wesl_source {
                Some(src) => Some((src, pre.has_push_constants)),
                None => None,
            },
            TargetDialect::Msl => match pre.msl_source {
                Some(src) => Some((src, pre.has_push_constants)),
                None => None,
            },
            TargetDialect::Glsl => match pre.glsl_source {
                Some(src) => Some((src, pre.has_push_constants)),
                None => None,
            },
        }
    }

    /// Registers a source that `//!include` can splice in.
    ///
    /// Stems are the include namespace: `include/quant4.tmpl.wgsl`, `include/quant4`, and
    /// `quant4` all register — and are all resolved as — `quant4`, matching the uniqueness
    /// rule [`crate::build_support`] enforces on a shader directory. Registering a second
    /// source under a stem replaces the first.
    #[must_use]
    pub fn include(mut self, name: impl Into<Text>, source: impl Into<Text>) -> Self {
        self.precompiled = None;
        self.includes.insert(stem_of(name.into()), source.into());
        self
    }

    /// Registers every `(name, source)` pair in `sources` as an include.
    ///
    /// Pairs have the shape of the `FRAGMENTS` constant [`crate::build_support`]
    /// generates, which is how a whole shader directory becomes available to
    /// `//!include` without reading the filesystem at runtime.
    #[must_use]
    pub fn include_all<N, S>(mut self, sources: impl IntoIterator<Item = (N, S)>) -> Self
    where
        N: Into<Text>,
        S: Into<Text>,
    {
        for (name, source) in sources {
            self = self.include(name, source);
        }
        self
    }

    /// Registers `(name, source)` only if no include is already registered under `name`'s stem
    /// (allowing hot-reloaded templates to override individual fragments while falling back to
    /// embedded fragments for the rest).
    #[must_use]
    pub fn include_if_absent(mut self, name: impl Into<Text>, source: impl Into<Text>) -> Self {
        let key = stem_of(name.into());
        if !self.includes.contains_key(&key) {
            self.precompiled = None;
            self.includes.insert(key, source.into());
        }
        self
    }

    /// Registers every `(name, source)` pair in `sources` whose stem is not already present.
    #[must_use]
    pub fn include_all_if_absent<N, S>(mut self, sources: impl IntoIterator<Item = (N, S)>) -> Self
    where
        N: Into<Text>,
        S: Into<Text>,
    {
        for (name, source) in sources {
            self = self.include_if_absent(name, source);
        }
        self
    }

    /// Binds a `types:` declaration to a built-in [`WgslType`], emitted as `alias <name> = <ty>;`.
    #[must_use]
    pub fn define_type(mut self, name: impl Into<Text>, ty: WgslType) -> Self {
        let key = name.into();
        self.precompiled = None;
        self.arguments.struct_types.remove(&key);
        self.arguments.types.insert(key, ty);
        self
    }

    /// Binds a `types:` declaration to a user-defined struct variant (`enum(struct Foo, ...)`),
    /// emitted as `alias <name> = <struct_name>;`.
    #[must_use]
    pub fn define_struct_type(
        mut self,
        name: impl Into<Text>,
        struct_name: impl Into<Text>,
    ) -> Self {
        let key = name.into();
        self.precompiled = None;
        self.arguments.types.remove(&key);
        self.arguments.struct_types.insert(key, struct_name.into());
        self
    }

    /// Binds a `types:` declaration to any [`crate::TypeBinding`] (built-in or user-defined struct).
    #[must_use]
    pub fn define_type_binding(
        self,
        name: impl Into<Text>,
        binding: crate::param::TypeBinding,
    ) -> Self {
        match binding {
            crate::param::TypeBinding::Builtin(ty) => self.define_type(name, ty),
            crate::param::TypeBinding::Struct(st) => self.define_struct_type(name, st),
        }
    }

    /// Binds a `u32` declaration, emitted as `const <name>: u32 = <value>u;`.
    #[must_use]
    pub fn define_u32(self, name: impl Into<Text>, value: u32) -> Self {
        self.define_value(name, ScalarValue::U32(value))
    }

    /// Binds an `i32` declaration, emitted as `const <name>: i32 = <value>i;`.
    #[must_use]
    pub fn define_i32(self, name: impl Into<Text>, value: i32) -> Self {
        self.define_value(name, ScalarValue::I32(value))
    }

    /// Binds an `f32` declaration, emitted as `const <name>: f32 = <value>f;`.
    #[must_use]
    pub fn define_f32(self, name: impl Into<Text>, value: f32) -> Self {
        self.define_value(name, ScalarValue::F32(value))
    }

    /// Binds an `f16` declaration, emitted as `const <name>: f16 = <value>h;` and synthesizing `enable f16;`.
    #[must_use]
    pub fn define_f16(self, name: impl Into<Text>, value: f32) -> Self {
        self.define_value(name, ScalarValue::F16(value))
    }

    /// Binds a `bool` declaration, emitted as `const <name>: bool = <value>;`.
    #[must_use]
    pub fn define_bool(self, name: impl Into<Text>, value: bool) -> Self {
        self.define_value(name, ScalarValue::Bool(value))
    }

    /// Binds a symbolic unit `enum(...)` parameter by variant name (e.g. `"Multiply"`),
    /// lowering it to its zero-based `const <NAME>: u32 = <idx>u;` discriminant.
    #[must_use]
    pub fn define_enum(mut self, name: impl Into<Text>, variant: impl Into<Text>) -> Self {
        let key = name.into();
        self.precompiled = None;
        self.arguments.values.remove(&key);
        self.arguments.enums.insert(key, variant.into());
        self
    }

    /// Expands this template using the process-wide bounded [`crate::ExpansionCache`], returning
    /// a zero-copy [`crate::CachedShader`] (`Arc<str>`) in `O(1)` on repeat calls.
    ///
    /// # Errors
    ///
    /// As [`Self::expand`].
    pub fn expand_cached(&self) -> Result<crate::cache::CachedShader> {
        self.expand_cached_for(self.default_dialect)
    }

    /// Expands and lowers this template for `dialect` through [`crate::global_expansion_cache`].
    ///
    /// # Errors
    ///
    /// As [`Self::expand_for`].
    pub fn expand_cached_for(&self, dialect: TargetDialect) -> Result<crate::cache::CachedShader> {
        crate::cache::global_expansion_cache().expand(self, dialect)
    }

    /// Expands and lowers this template for `dialect` using an explicit [`crate::ExpansionCache`].
    ///
    /// # Errors
    ///
    /// As [`Self::expand_for`].
    pub fn expand_cached_in(
        &self,
        cache: &crate::cache::ExpansionCache,
        dialect: TargetDialect,
    ) -> Result<crate::cache::CachedShader> {
        cache.expand(self, dialect)
    }

    /// Records a typed value binding.
    #[must_use]
    fn define_value(mut self, name: impl Into<Text>, value: ScalarValue) -> Self {
        let key = name.into();
        self.precompiled = None;
        self.arguments.enums.remove(&key);
        self.arguments.values.insert(key, value);
        self
    }

    /// Clears any attached [`PrecompiledPoint`] and parameter bindings while retaining source and
    /// registered includes (used by generated `Params::expand_reloaded_for` so reloading never
    /// serves stale precompiled text or inherits unrelated caller bindings).
    #[must_use]
    pub fn reset_bindings(mut self) -> Self {
        self.precompiled = None;
        self.arguments = Arguments::default();
        self
    }

    /// Binds every type, symbolic enum, and value parameter from a [`crate::header::TestPoint`]
    /// onto this template.
    #[must_use]
    pub fn bind_test_point(mut self, point: &crate::header::TestPoint) -> Self {
        for (name, ty) in &point.types {
            self = self.define_type(name.clone(), *ty);
        }
        for (name, st) in &point.struct_types {
            self = self.define_struct_type(name.clone(), st.clone());
        }
        for (name, val) in &point.params {
            if let Some(var_name) = point.enums.get(name) {
                self = self.define_enum(name.clone(), var_name.clone());
            } else {
                self = self.define_value(name.clone(), *val);
            }
        }
        self
    }

    /// Expands the template for its configured native default dialect ([`TargetDialect::Vulkan`]
    /// by default, or the template's source dialect when constructed via `Params::template()`).
    ///
    /// # Errors
    ///
    /// Returns an [`Error`](crate::Error) for any declaration, binding, body, or structural problem;
    /// see [`ErrorKind`] for the catalogue.
    pub fn expand(&self) -> Result<String> {
        self.expand_for(self.default_dialect)
            .map(ExpandedShader::into_string)
    }

    /// Returns a fast deterministic 64-bit FNV-1a content hash of this template's root source and
    /// all registered include sources (`md-tmpl::Template::source_hash` parity).
    ///
    /// Useful for detecting unchanged files during live hot-reload without re-parsing.
    #[must_use]
    pub fn source_hash(&self) -> u64 {
        crate::compiled::compute_source_hash(&self.source, &self.includes)
    }

    /// Returns `true` when an include fragment with the stem of `name` is already registered.
    #[must_use]
    pub fn has_include(&self, name: &str) -> bool {
        self.includes.contains_key(include_stem(name))
    }

    /// Internal borrowed accessor for the root source (`Cow<'static, str>`).
    #[must_use]
    pub(crate) const fn raw_source(&self) -> &Text {
        &self.source
    }

    /// Internal borrowed accessor for registered include sources.
    #[must_use]
    pub(crate) const fn raw_includes(&self) -> &BTreeMap<Text, Text> {
        &self.includes
    }

    /// Iterates over every registered `'static` `(stem, source)` include fragment on this template.
    pub fn static_include_entries(
        &self,
    ) -> impl Iterator<Item = (&'static str, &'static str)> + '_ {
        self.includes.iter().filter_map(|(k, v)| match (k, v) {
            (Cow::Borrowed(sk), Cow::Borrowed(sv)) => Some((*sk, *sv)),
            _ => None,
        })
    }

    /// Iterates over every registered `(stem, source)` include fragment on this template.
    pub fn include_entries(&self) -> impl Iterator<Item = (&str, &str)> {
        self.includes.iter().map(|(k, v)| (k.as_ref(), v.as_ref()))
    }

    /// Pre-compiles and validates this template into a reusable, thread-safe
    /// [`crate::CompiledTemplate`] (`Arc`-backed segment IR with pre-typed conditions).
    ///
    /// # Errors
    ///
    /// As [`crate::CompiledTemplate::compile`].
    pub fn compile(&self) -> Result<crate::compiled::CompiledTemplate> {
        crate::compiled::CompiledTemplate::compile(self)
    }

    /// Appends the expanded shader for [`Self::default_dialect`] directly into `out` (matching
    /// `md-tmpl`'s `render_into`), reusing `out`'s allocation and leaving `out` untouched on error.
    ///
    /// # Errors
    ///
    /// As [`Self::expand`].
    pub fn expand_into(&self, out: &mut String) -> Result<()> {
        self.expand_for_into(self.default_dialect, out)
    }

    /// Appends the expanded shader lowered for `dialect` directly into `out`, reusing `out`'s
    /// allocation and leaving `out` untouched on error.
    ///
    /// # Errors
    ///
    /// As [`Self::expand_for`].
    pub fn expand_for_into(&self, dialect: TargetDialect, out: &mut String) -> Result<()> {
        if let Some((source, _has_push)) = self.precompiled_for(dialect) {
            out.push_str(source);
            return Ok(());
        }
        let compiled = crate::compiled::compile_or_get_cached(ROOT_UNIT, self, dialect)?;
        let _has_push =
            compiled.expand_args_into(Some(ROOT_UNIT), &self.arguments, dialect, out)?;
        Ok(())
    }

    /// Expands the template and lowers address-space syntax for `dialect`.
    ///
    /// `'static` sources (including every `build.rs`-generated `Params` expansion) automatically
    /// reuse a memoized [`crate::CompiledTemplate`] segment IR so repeated specializations across
    /// different parameter bindings never re-parse frontmatter, directives, or conditions.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`](crate::Error) for any declaration, binding, body, or structural problem.
    pub fn expand_for(&self, dialect: TargetDialect) -> Result<ExpandedShader> {
        self.expand_unit_for(ROOT_UNIT, dialect)
    }

    /// Expands the template using `root_unit` as the diagnostic unit name for the root shader.
    pub(crate) fn expand_unit_for(
        &self,
        root_unit: &str,
        dialect: TargetDialect,
    ) -> Result<ExpandedShader> {
        if let Some((source, has_push_constants)) = self.precompiled_for(dialect) {
            return Ok(ExpandedShader::from_static(source, has_push_constants));
        }
        let compiled = crate::compiled::compile_or_get_cached(root_unit, self, dialect)?;
        compiled.expand_args_for(Some(root_unit), &self.arguments, dialect)
    }

    /// Expands via the reference uncompiled line walker (retained for differential parity testing
    /// and pre-parsed build-time matrix expansion).
    #[doc(hidden)]
    pub fn expand_uncompiled_for(&self, dialect: TargetDialect) -> Result<ExpandedShader> {
        if let Some((source, has_push_constants)) = self.precompiled_for(dialect) {
            return Ok(ExpandedShader::from_static(source, has_push_constants));
        }
        let known = crate::key::include_headers(&self.includes);
        let header = Header::parse_with_known(ROOT_UNIT, &self.source, &known)?;
        let body = self.expand_wgsl_body_with_known(ROOT_UNIT, &header, &known, dialect)?;
        let slot = header
            .webgpu_push_slot
            .unwrap_or(PushConstantSlot::DEFAULT_WEBGPU);
        try_lower_dialect_with_slot(ROOT_UNIT, body, dialect, slot)
    }

    /// Expands the template into an unlowered WGSL/MSL body (with synthesized `enable`,
    /// `alias`, and `const` prologue spliced in) using pre-parsed `root_header` and
    /// `known_headers` so build-time matrix expansion never re-parses headers.
    pub(crate) fn expand_wgsl_body_with_known(
        &self,
        root_unit: &str,
        root_header: &Header,
        known_headers: &BTreeMap<String, Header>,
        dialect: TargetDialect,
    ) -> Result<String> {
        expand_body(
            root_unit,
            &self.source,
            root_header,
            &self.arguments,
            IncludeMap::Cow(&self.includes),
            known_headers,
            dialect,
        )
    }
}

/// Expands a `test-matrix:` point borrowing `source` and `includes` with zero `String` clones.
pub(crate) fn expand_point_body_borrowed(
    root_unit: &str,
    source: &str,
    root_header: &Header,
    point: &crate::header::TestPoint,
    includes: &BTreeMap<&str, &str>,
    known_headers: &BTreeMap<String, Header>,
    dialect: TargetDialect,
) -> Result<String> {
    let mut arguments = Arguments::default();
    for (name, &ty) in &point.types {
        arguments.types.insert(Cow::Borrowed(name.as_str()), ty);
    }
    for (name, st) in &point.struct_types {
        arguments
            .struct_types
            .insert(Cow::Borrowed(name.as_str()), Cow::Borrowed(st.as_str()));
    }
    for (name, &val) in &point.params {
        if let Some(var_name) = root_header
            .params
            .get(name)
            .and_then(|vp| vp.constraint.symbolic_variant(val))
        {
            arguments
                .enums
                .insert(Cow::Borrowed(name.as_str()), Cow::Borrowed(var_name));
        } else {
            arguments.values.insert(Cow::Borrowed(name.as_str()), val);
        }
    }
    expand_body(
        root_unit,
        source,
        root_header,
        &arguments,
        IncludeMap::Borrowed(includes),
        known_headers,
        dialect,
    )
}

/// Shared unlowered expansion worker over either owned/static or borrowed include maps.
fn expand_body<'a>(
    root_unit: &str,
    source: &str,
    root_header: &Header,
    arguments: &Arguments<'_>,
    includes: IncludeMap<'a>,
    known_headers: &'a BTreeMap<String, Header>,
    dialect: TargetDialect,
) -> Result<String> {
    let wesl_mode = match dialect {
        TargetDialect::Vulkan | TargetDialect::WebGpu | TargetDialect::Wesl => {
            WeslValidationMode::FullWgslOrWesl
        }
        TargetDialect::Msl | TargetDialect::Glsl => WeslValidationMode::Disabled,
    };
    let mut module = Module {
        includes,
        known_headers,
        wesl_mode,
        prologue: Prologue::default(),
        expanded: BTreeSet::new(),
        headers: BTreeMap::new(),
        in_progress: Vec::new(),
        include_contracts: Vec::new(),
    };
    let root = scope::bind(
        root_unit,
        root_header,
        arguments,
        &Caller::Root,
        &mut module.prologue,
    )?;

    let mut body = String::with_capacity(source.len().saturating_mul(2));
    walk(
        root_unit,
        source,
        root_header,
        wesl_mode,
        &mut Unit {
            module: &mut module,
            scope: &root,
            out: &mut body,
        },
    )?;

    let prologue = module.prologue.render_for_dialect(&body, dialect);
    synth::splice_prologue(&mut body, &prologue);

    if wesl_mode == WeslValidationMode::FullWgslOrWesl {
        let mut expanded_header = Header {
            types: root_header.types.clone(),
            enums: root_header.enums.clone(),
            consts: root_header.consts.clone(),
            params: root_header.params.clone(),
            overrides: root_header.overrides.clone(),
            end_line: 0,
            ..Header::default()
        };
        for frag_header in module.headers.values() {
            for (k, v) in &frag_header.types {
                expanded_header
                    .types
                    .entry(k.clone())
                    .or_insert_with(|| v.clone());
            }
            for (k, v) in &frag_header.enums {
                expanded_header
                    .enums
                    .entry(k.clone())
                    .or_insert_with(|| v.clone());
            }
            for (k, v) in &frag_header.consts {
                expanded_header
                    .consts
                    .entry(k.clone())
                    .or_insert_with(|| v.clone());
            }
            for (k, v) in &frag_header.params {
                expanded_header
                    .params
                    .entry(k.clone())
                    .or_insert_with(|| v.clone());
            }
            for (k, v) in &frag_header.overrides {
                expanded_header
                    .overrides
                    .entry(k.clone())
                    .or_insert_with(|| v.clone());
            }
        }
        crate::wesl::validate_wesl_body(root_unit, &body, &expanded_header, wesl_mode)?;
    }

    for (unit_name, line, target, reqs) in &module.include_contracts {
        for req in reqs {
            if !crate::header::source_satisfies_requirement(&body, req) {
                return Err(crate::error::Error::new(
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

    Ok(body)
}

/// Borrowed view over registered include fragments keyed by stem.
#[derive(Clone, Copy)]
enum IncludeMap<'a> {
    Cow(&'a BTreeMap<Text, Text>),
    Borrowed(&'a BTreeMap<&'a str, &'a str>),
}

impl<'a> IncludeMap<'a> {
    fn get_key_value(&self, stem: &str) -> Option<(&'a str, &'a str)> {
        match *self {
            Self::Cow(map) => map
                .get_key_value(stem)
                .map(|(k, v)| (k.as_ref(), v.as_ref())),
            Self::Borrowed(map) => map.get_key_value(stem).map(|(&k, &v)| (k, v)),
        }
    }

    fn available_names(&self) -> String {
        match *self {
            Self::Cow(map) => render_names(map.keys()),
            Self::Borrowed(map) => render_names(map.keys().copied()),
        }
    }
}

/// Reduces an include name to its stem without copying a borrowed name.
fn stem_of(name: Text) -> Text {
    match name {
        Cow::Borrowed(name) => Cow::Borrowed(include_stem(name)),
        Cow::Owned(name) => Cow::Owned(include_stem(&name).to_owned()),
    }
}

/// Joins include stems when a cycle is rendered into a diagnostic.
const CYCLE_ARROW: &str = " -> ";

/// One expansion run: the module-wide state that outlives any single unit.
struct Module<'a> {
    /// Registered include sources keyed by stem.
    includes: IncludeMap<'a>,
    /// Pre-parsed include headers keyed by stem, avoiding redundant `Header::parse` passes.
    known_headers: &'a BTreeMap<String, Header>,
    /// WESL validation mode active for this target dialect.
    wesl_mode: WeslValidationMode,
    /// Declarations every unit contributed to the module's flat WGSL namespace.
    prologue: Prologue,
    /// Stem and argument signature of every include already spliced in.
    expanded: BTreeSet<(&'a str, String)>,
    /// Parsed include headers by stem, so a fragment included from five kernels parses once.
    headers: BTreeMap<&'a str, Rc<Header>>,
    /// Stems of the includes currently being walked, outermost first.
    ///
    /// An `//!include` naming a stem already on this stack is a cycle.
    in_progress: Vec<&'a str>,
    /// Typed `requires:` contracts collected from active `//!include`s, verified against the final module.
    include_contracts: Vec<(
        String,
        usize,
        String,
        Vec<crate::header::IncludeRequirement>,
    )>,
}

impl<'a> Module<'a> {
    /// Splices in an `//!include`, binding it from the `with` clause and nothing else.
    fn expand_include(
        &mut self,
        at: Site<'_>,
        target: &str,
        bindings: &[(&str, &str)],
        parent: &Scope<'_>,
        out: &mut String,
    ) -> Result<()> {
        let (stem, source) = self.resolve_include(target).ok_or_else(|| {
            at.error(ErrorKind::UnknownInclude {
                name: target.to_owned(),
                available: self.includes.available_names(),
            })
        })?;
        if self.in_progress.contains(&stem) {
            return Err(at.error(ErrorKind::IncludeCycle {
                chain: self.render_cycle(stem),
            }));
        }
        let header = self.include_header(stem, target, source)?;
        let caller = Caller::Include {
            unit: at.unit,
            line: at.line,
            target,
        };

        let mut arguments = Arguments::default();
        for (idx, &(param, value)) in bindings.iter().enumerate() {
            if bindings
                .get(..idx)
                .is_some_and(|prev| prev.iter().any(|&(seen, _)| seen == param))
            {
                return Err(at.error(ErrorKind::DuplicateIncludeBinding {
                    include: target.to_owned(),
                    param: param.to_owned(),
                }));
            }
            let resolved =
                scope::resolve_include_argument(&header, parent, &caller, target, param, value)?;
            arguments.insert(param, resolved);
        }

        let scope = scope::bind(target, &header, &arguments, &caller, &mut self.prologue)?;
        if !header.requires.is_empty() {
            self.include_contracts.push((
                at.unit.to_owned(),
                at.line,
                target.to_owned(),
                header.requires.clone(),
            ));
        }
        if !self.expanded.insert((stem, scope.signature())) {
            return Ok(());
        }
        let wesl_mode = self.wesl_mode;
        self.in_progress.push(stem);
        let walked = walk(
            target,
            source,
            &header,
            wesl_mode,
            &mut Unit {
                module: self,
                scope: &scope,
                out,
            },
        );
        self.in_progress.pop();
        walked
    }

    /// Renders the open include chain followed by the stem that closes the cycle.
    fn render_cycle(&self, repeated: &str) -> String {
        self.in_progress
            .iter()
            .copied()
            .chain(core::iter::once(repeated))
            .collect::<Vec<_>>()
            .join(CYCLE_ARROW)
    }

    /// Looks up a registered include by the stem of `target`.
    ///
    /// Returns references tied to the template rather than to `self`, so the source stays
    /// readable while `self` is reborrowed mutably to expand it.
    fn resolve_include(&self, target: &str) -> Option<(&'a str, &'a str)> {
        self.includes.get_key_value(include_stem(target))
    }

    /// Returns an include's parsed header, reusing `self.known_headers` when available
    /// and caching under `stem` so each include header is parsed at most once.
    fn include_header(&mut self, stem: &'a str, target: &str, source: &str) -> Result<Rc<Header>> {
        if let Some(header) = self.headers.get(stem) {
            return Ok(Rc::clone(header));
        }
        if let Some(known) = self.known_headers.get(stem) {
            let header = Rc::new(known.clone());
            self.headers.insert(stem, Rc::clone(&header));
            return Ok(header);
        }
        let header = Rc::new(Header::parse_with_known(
            target,
            source,
            self.known_headers,
        )?);
        self.headers.insert(stem, Rc::clone(&header));
        Ok(header)
    }
}

/// Expansion's side of the body walk: one unit's bound scope and output buffer, over the
/// module-wide state.
struct Unit<'e, 'a, 'h> {
    /// The expansion this unit belongs to.
    module: &'e mut Module<'a>,
    /// The unit's fully bound parameters.
    scope: &'e Scope<'h>,
    /// Where the unit's emitted lines go.
    out: &'e mut String,
}

impl<'u> Visitor<'u> for Unit<'_, '_, '_> {
    fn include_requires(&self, target: &str) -> &[crate::header::IncludeRequirement] {
        let stem = include_stem(target);
        self.module
            .known_headers
            .get(stem)
            .map_or(&[], |hdr| hdr.requires.as_slice())
    }

    fn condition(&mut self, at: Site<'_>, condition: &Condition<'u>) -> Result<bool> {
        condition.holds(self.scope).map_err(|kind| at.error(kind))
    }

    fn check_condition(&mut self, at: Site<'_>, condition: &Condition<'u>) -> Result<()> {
        condition.check(self.scope).map_err(|kind| at.error(kind))
    }

    fn bound_type(&self, param: &str) -> Option<WgslType> {
        self.scope.types.get(param).copied()
    }

    fn bound_struct_type(&self, param: &str) -> Option<&str> {
        self.scope.struct_types.get(param).map(String::as_str)
    }

    fn bound_value(&self, param: &str) -> Option<ScalarValue> {
        self.scope.values.get(param).copied()
    }

    fn source_line(&mut self, line: &'u str, emitting: bool) {
        if emitting {
            self.out.push_str(line);
            self.out.push('\n');
        }
    }

    fn panic(&mut self, at: Site<'_>, message: &'u str, emitting: bool) -> Result<()> {
        if !emitting {
            return Ok(());
        }
        let rendered =
            placeholder::interpolate(at.unit, at.line, message, &self.scope.panic_values())?;
        Err(at.error(ErrorKind::ExplicitPanic { message: rendered }))
    }

    fn assert_invariant(
        &mut self,
        at: Site<'_>,
        condition: &Condition<'u>,
        message: &'u str,
        emitting: bool,
    ) -> Result<()> {
        if !emitting {
            return Ok(());
        }
        let holds = condition.holds(self.scope).map_err(|kind| at.error(kind))?;
        if holds {
            return Ok(());
        }
        let rendered =
            placeholder::interpolate(at.unit, at.line, message, &self.scope.panic_values())?;
        Err(at.error(ErrorKind::AssertionFailed {
            condition: condition.to_string(),
            message: rendered,
        }))
    }

    fn include(
        &mut self,
        at: Site<'_>,
        target: &'u str,
        bindings: &[(&'u str, &'u str)],
        emitting: bool,
    ) -> Result<()> {
        if !emitting {
            return Ok(());
        }
        self.module
            .expand_include(at, target, bindings, self.scope, self.out)
    }
}
