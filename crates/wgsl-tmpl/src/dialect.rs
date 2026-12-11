//! Target compute backend dialect lowering (`Vulkan`, `WebGpu`, `Msl`, `Glsl`).
//!
//! Lowering takes the expanded source by value: the common cases (no push constants,
//! or a Vulkan rewrite that only shortens `push_constant` to `immediate`) finish without
//! allocating a second copy of the shader.

use core::ops::Range;
use std::borrow::Cow;

use crate::{
    comment::CommentState,
    error::{Error, ErrorKind, Result},
    names::is_identifier_char,
};

/// The Vulkan spelling of the address space, as written in shader sources.
pub(crate) const PUSH_CONSTANT_SPELLING: &str = "push_constant";
/// The spelling `naga` 30 and later expects.
pub(crate) const IMMEDIATE_SPELLING: &str = "immediate";
/// The `var` keyword that introduces an address-space declaration.
const KW_VAR: &str = "var";
/// Opens the address space of a `var` declaration.
const ANGLE_OPEN: char = '<';
/// Closes the address space of a `var` declaration.
const ANGLE_CLOSE: char = '>';
/// Default bind-group index used when WebGPU lowers `var<push_constant>` to `var<uniform>`.
pub const DEFAULT_WEBGPU_PUSH_GROUP: u32 = 1;
/// Default binding index used when WebGPU lowers `var<push_constant>` to `var<uniform>`.
pub const DEFAULT_WEBGPU_PUSH_BINDING: u32 = 0;

/// Target `@group(G) @binding(B)` slot used when [`TargetDialect::WebGpu`] lowers
/// `var<push_constant>` / `var<immediate>` to `var<uniform>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PushConstantSlot {
    /// Target bind-group index (`@group(G)`).
    pub group: u32,
    /// Target binding index (`@binding(B)`).
    pub binding: u32,
}

impl PushConstantSlot {
    /// Default WebGPU uniform-ring push-constant slot (`@group(1) @binding(0)`),
    /// matching `UniformBufferRing` in `gpu-compute`.
    pub const DEFAULT_WEBGPU: Self = Self {
        group: DEFAULT_WEBGPU_PUSH_GROUP,
        binding: DEFAULT_WEBGPU_PUSH_BINDING,
    };

    /// Renders the `@group(G) @binding(B) var<uniform>` prefix for this slot.
    #[must_use]
    pub fn render_uniform_decl(self) -> String {
        format!(
            "@group({}) @binding({}) var<uniform>",
            self.group, self.binding
        )
    }

    /// Renders `@group(G) @binding(B) <vis> var<uniform>` preserving WESL visibility.
    #[must_use]
    pub(crate) fn render_uniform_decl_with_visibility(self, vis: &str) -> String {
        format!(
            "@group({}) @binding({}) {vis} var<uniform>",
            self.group, self.binding
        )
    }
}

impl Default for PushConstantSlot {
    fn default() -> Self {
        Self::DEFAULT_WEBGPU
    }
}

/// Stable 64-bit FNV-1a fingerprint of an expanded shader source, normalized across
/// line endings (`\r\n` vs `\n`), comments (`//` and nested `/* ... */`), and trailing
/// whitespace.
///
/// Build scripts record it next to precompiled SPIR-V / `.metallib` binaries and the
/// runtime recomputes it for the template it is about to compile: a precompiled binary
/// may only be used when the fingerprints match, while comment edits or CRLF checkout
/// differences never cause spurious cache invalidations.
#[must_use]
pub fn source_fingerprint(source: &str) -> u64 {
    let mut hasher = tmpl_core::hash::Hasher64::new();
    let mut comments = CommentState::new();
    let mut line_buf = String::new();

    for raw_line in source.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        line_buf.clear();
        let mut first_segment = true;
        comments.for_each_code_segment(line, |segment| {
            if !first_segment
                && !line_buf.is_empty()
                && !line_buf.ends_with(char::is_whitespace)
                && !segment.starts_with(char::is_whitespace)
            {
                line_buf.push(' ');
            }
            line_buf.push_str(segment);
            first_segment = false;
        });
        let normalized = line_buf.trim();
        if normalized.is_empty() {
            continue;
        }
        let mut prev_ws = false;
        for byte in normalized.bytes() {
            if byte == b' ' || byte == b'\t' {
                if !prev_ws {
                    hasher.write_u8(b' ');
                    prev_ws = true;
                }
            } else {
                hasher.write_u8(byte);
                prev_ws = false;
            }
        }
        hasher.write_u8(b'\n');
    }

    hasher.finish()
}

/// Target backend dialect for shader template expansion and address-space lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum TargetDialect {
    /// Vulkan / SPIR-V via Naga (`var<push_constant>` lowered to `var<immediate>`).
    #[default]
    Vulkan,
    /// WebGPU (`var<push_constant>` / `var<immediate>` lowered to `@group(1) @binding(0) var<uniform>`).
    WebGpu,
    /// WESL (WebGPU Extended Shading Language: `@group(G) @binding(B) var<uniform>` push-constant
    /// lowering plus canonical `ImportStatement* GlobalDirective* GlobalDeclaration*` hoisting).
    Wesl,
    /// Metal Shading Language (`using Name = <msl_type>;` and `constant <msl_type> NAME = <literal>;`).
    Msl,
    /// GLSL 460 (`#define Name <glsl_type>` and `const <glsl_type> NAME = <literal>;`).
    Glsl,
}

/// Result of template expansion and target dialect lowering.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpandedShader {
    /// Expanded and dialect-lowered shader source (`Cow::Borrowed` for precompiled points,
    /// `Cow::Owned` for dynamically expanded shaders).
    pub source: Cow<'static, str>,
    /// True if the shader declared a push-constant / immediate / MSL constant-param block.
    pub has_push_constants: bool,
}

impl ExpandedShader {
    /// Constructs a zero-allocation [`ExpandedShader`] backed by a `'static` precompiled shader slice.
    #[must_use]
    pub const fn from_static(source: &'static str, has_push_constants: bool) -> Self {
        Self {
            source: Cow::Borrowed(source),
            has_push_constants,
        }
    }

    /// Constructs an [`ExpandedShader`] backed by an owned `String`.
    #[must_use]
    pub(crate) const fn from_owned(source: String, has_push_constants: bool) -> Self {
        Self {
            source: Cow::Owned(source),
            has_push_constants,
        }
    }

    /// Returns the expanded shader source as a `&str` slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.source
    }

    /// Consumes `self` and returns an owned `String` (allocating only when borrowed).
    #[must_use]
    pub fn into_string(self) -> String {
        self.source.into_owned()
    }

    /// Returns the hardware [`crate::DeviceFeatures`] required to compile this shader under `dialect`.
    #[must_use]
    pub fn required_features(&self, dialect: TargetDialect) -> crate::features::DeviceFeatures {
        crate::features::detect_required_features(&self.source, dialect)
    }

    /// Returns the subset of features required by this shader that are missing from `available`.
    #[must_use]
    pub fn missing_features(
        &self,
        available: crate::features::DeviceFeatures,
        dialect: TargetDialect,
    ) -> crate::features::DeviceFeatures {
        self.required_features(dialect).missing_from(available)
    }

    /// Returns `true` when `available` satisfies every hardware feature required by this shader.
    #[must_use]
    pub fn is_supported_on(
        &self,
        available: crate::features::DeviceFeatures,
        dialect: TargetDialect,
    ) -> bool {
        available.supports(self.required_features(dialect))
    }

    /// Returns the normalized 64-bit [`source_fingerprint`] of this expanded shader.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        source_fingerprint(&self.source)
    }

    /// Returns the collision-resistant 128-bit [`crate::source_fingerprint_128`] of this shader.
    #[must_use]
    pub fn fingerprint_128(&self) -> u128 {
        crate::cache::source_fingerprint_128(&self.source)
    }
}

impl AsRef<str> for ExpandedShader {
    fn as_ref(&self) -> &str {
        &self.source
    }
}

impl core::ops::Deref for ExpandedShader {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.source
    }
}

/// Build-time pre-expanded shader sources for a `TEST_MATRIX` point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrecompiledPoint {
    /// Expanded and lowered source for [`TargetDialect::Vulkan`] (empty for non-WGSL templates).
    pub vulkan_source: &'static str,
    /// Expanded and lowered source for [`TargetDialect::WebGpu`] (empty for non-WGSL templates).
    pub webgpu_source: &'static str,
    /// Expanded and canonicalized source for [`TargetDialect::Wesl`] when precompiled from a `.tmpl.wesl` template.
    pub wesl_source: Option<&'static str>,
    /// Expanded source for [`TargetDialect::Msl`] when precompiled from a `.tmpl.metal` template.
    pub msl_source: Option<&'static str>,
    /// Expanded source for [`TargetDialect::Glsl`] when precompiled from a `.tmpl.glsl` template.
    pub glsl_source: Option<&'static str>,
    /// True if the shader declared a push-constant / immediate / MSL constant-param block.
    pub has_push_constants: bool,
}

impl PrecompiledPoint {
    /// Returns the pre-expanded shader for `dialect`, or `None` when this point carries
    /// no precompiled source for that dialect.
    #[must_use]
    pub const fn expanded_for(self, dialect: TargetDialect) -> Option<ExpandedShader> {
        let source = match dialect {
            TargetDialect::Vulkan => {
                if self.vulkan_source.is_empty() {
                    return None;
                }
                self.vulkan_source
            }
            TargetDialect::WebGpu => {
                if self.webgpu_source.is_empty() {
                    return None;
                }
                self.webgpu_source
            }
            TargetDialect::Wesl => match self.wesl_source {
                Some(src) => src,
                None => return None,
            },
            TargetDialect::Msl => match self.msl_source {
                Some(src) => src,
                None => return None,
            },
            TargetDialect::Glsl => match self.glsl_source {
                Some(src) => src,
                None => return None,
            },
        };
        Some(ExpandedShader::from_static(source, self.has_push_constants))
    }

    /// Looks up `point` in `matrix` and returns its matching precompiled shader for `dialect`.
    ///
    /// Returns `None` in `O(1)` without scanning `matrix` when `precompiled` is empty
    /// (slim `Lazy` or non-test `TestOnly` builds).
    #[must_use]
    pub fn lookup<P: PartialEq>(
        point: &P,
        matrix: &[P],
        precompiled: &[Self],
        dialect: TargetDialect,
    ) -> Option<ExpandedShader> {
        if precompiled.is_empty() {
            return None;
        }
        let idx = matrix.iter().position(|candidate| candidate == point)?;
        precompiled.get(idx)?.expanded_for(dialect)
    }
}

/// Lowers `var<push_constant>` / `var<immediate>` address spaces for the specified [`TargetDialect`].
///
/// Prefer [`try_lower_dialect`] or [`try_lower_dialect_with_slot`] when WebGPU push-constant
/// slot collision errors should be propagated as [`Err`] rather than logged.
#[must_use]
pub fn lower_dialect(source: impl Into<String>, dialect: TargetDialect) -> ExpandedShader {
    match dialect {
        TargetDialect::Vulkan => lower_vulkan(source.into()),
        TargetDialect::WebGpu => {
            let raw = source.into();
            if let Some(line) =
                find_webgpu_push_slot_collision_line(&raw, PushConstantSlot::DEFAULT_WEBGPU)
            {
                tracing::warn!(
                    line,
                    group = PushConstantSlot::DEFAULT_WEBGPU.group,
                    binding = PushConstantSlot::DEFAULT_WEBGPU.binding,
                    "wgsl-tmpl: lower_dialect encountered WebGPU push-constant slot collision; use try_lower_dialect to handle as Result"
                );
            }
            lower_webgpu_unchecked(raw, PushConstantSlot::DEFAULT_WEBGPU, false)
        }
        TargetDialect::Wesl => {
            let raw = source.into();
            if let Some(line) =
                find_webgpu_push_slot_collision_line(&raw, PushConstantSlot::DEFAULT_WEBGPU)
            {
                tracing::warn!(
                    line,
                    group = PushConstantSlot::DEFAULT_WEBGPU.group,
                    binding = PushConstantSlot::DEFAULT_WEBGPU.binding,
                    "wgsl-tmpl: lower_dialect encountered WESL push-constant slot collision; use try_lower_dialect to handle as Result"
                );
            }
            let lowered = lower_webgpu_unchecked(raw, PushConstantSlot::DEFAULT_WEBGPU, true);
            ExpandedShader {
                source: Cow::Owned(crate::wesl::canonicalize_wesl_module(lowered.as_str())),
                has_push_constants: lowered.has_push_constants,
            }
        }
        TargetDialect::Msl => {
            let text = source.into();
            let has_push_constants = has_msl_push_constant_buffer(&text);
            ExpandedShader {
                source: Cow::Owned(text),
                has_push_constants,
            }
        }
        TargetDialect::Glsl => {
            let text = source.into();
            let has_push_constants = has_glsl_push_constant(&text);
            ExpandedShader {
                source: Cow::Owned(text),
                has_push_constants,
            }
        }
    }
}

/// Fallible dialect lowering that fails loudly with [`ErrorKind::PushConstantSlotCollision`]
/// if a [`TargetDialect::WebGpu`] shader using `var<push_constant>` already declares
/// `@group(1) @binding(0)`.
///
/// # Errors
///
/// Returns [`ErrorKind::PushConstantSlotCollision`] on a WebGPU binding collision.
pub fn try_lower_dialect(
    unit: &str,
    source: impl Into<String>,
    dialect: TargetDialect,
) -> Result<ExpandedShader> {
    try_lower_dialect_with_slot(unit, source, dialect, PushConstantSlot::DEFAULT_WEBGPU)
}

/// Fallible dialect lowering with an explicit [`PushConstantSlot`] for [`TargetDialect::WebGpu`].
///
/// # Errors
///
/// Returns [`ErrorKind::PushConstantSlotCollision`] if `dialect == TargetDialect::WebGpu`,
/// the source uses `var<push_constant>` / `var<immediate>`, and the source already declares
/// `@group(slot.group) @binding(slot.binding)` in non-comment code.
pub fn try_lower_dialect_with_slot(
    unit: &str,
    source: impl Into<String>,
    dialect: TargetDialect,
    slot: PushConstantSlot,
) -> Result<ExpandedShader> {
    match dialect {
        TargetDialect::Vulkan => {
            let raw = source.into();
            if let Some(line) = crate::wesl::find_wesl_import_line(&raw) {
                return Err(Error::new(
                    unit,
                    line,
                    ErrorKind::InvalidWeslImport {
                        message: "WESL `import` statements require `TargetDialect::Wesl`; `Vulkan` emits standalone WGSL without module imports".to_owned(),
                    },
                ));
            }
            Ok(lower_vulkan(crate::wesl::hoist_wgsl_directives_if_needed(
                raw,
            )))
        }
        TargetDialect::WebGpu => {
            let raw = source.into();
            if let Some(line) = crate::wesl::find_wesl_import_line(&raw) {
                return Err(Error::new(
                    unit,
                    line,
                    ErrorKind::InvalidWeslImport {
                        message: "WESL `import` statements require `TargetDialect::Wesl`; `WebGpu` emits standalone WGSL without module imports".to_owned(),
                    },
                ));
            }
            lower_webgpu_checked(
                unit,
                crate::wesl::hoist_wgsl_directives_if_needed(raw),
                slot,
                false,
            )
        }
        TargetDialect::Wesl => {
            let raw = source.into();
            if !raw.contains(PUSH_CONSTANT_SPELLING) && !raw.contains(IMMEDIATE_SPELLING) {
                return Ok(ExpandedShader {
                    source: Cow::Owned(crate::wesl::canonicalize_wesl_module_owned(raw)),
                    has_push_constants: false,
                });
            }
            let lowered = lower_webgpu_checked(unit, raw, slot, true)?;
            let has_push_constants = lowered.has_push_constants;
            Ok(ExpandedShader {
                source: Cow::Owned(crate::wesl::canonicalize_wesl_module_owned(
                    lowered.into_string(),
                )),
                has_push_constants,
            })
        }
        TargetDialect::Msl => {
            let text = source.into();
            let has_push_constants = has_msl_push_constant_buffer(&text);
            Ok(ExpandedShader {
                source: Cow::Owned(text),
                has_push_constants,
            })
        }
        TargetDialect::Glsl => {
            let text = source.into();
            let has_push_constants = has_glsl_push_constant(&text);
            Ok(ExpandedShader {
                source: Cow::Owned(text),
                has_push_constants,
            })
        }
    }
}

/// Returns `Some(line)` (1-based) if `source` both uses `var<push_constant>` / `var<immediate>`
/// and already declares `@group(slot.group) @binding(slot.binding)` in non-comment WGSL.
#[must_use]
pub(crate) fn find_webgpu_push_slot_collision_line(
    source: &str,
    slot: PushConstantSlot,
) -> Option<usize> {
    let hits = collect_push_constant_hits(source);
    if hits.is_empty() {
        return None;
    }
    find_binding_slot_line(source, slot)
}

/// Scans non-comment WGSL/WESL declarations (including inside WESL `@if(...) { ... }` compound
/// blocks) for `@group(slot.group)` and `@binding(slot.binding)` on the same declaration,
/// preserving exact 1-based source line numbers across frontmatter and multi-line comments.
fn find_binding_slot_line(source: &str, target: PushConstantSlot) -> Option<usize> {
    let mut comments = CommentState::new();
    let mut clean = String::with_capacity(source.len());

    for raw_line in source.split_inclusive('\n') {
        let had_newline = raw_line.ends_with('\n');
        let line_no_nl = raw_line
            .strip_suffix("\r\n")
            .or_else(|| raw_line.strip_suffix('\n'))
            .unwrap_or(raw_line);
        comments.for_each_code_segment(line_no_nl, |seg| {
            clean.push_str(seg);
            clean.push(' ');
        });
        if had_newline {
            clean.push('\n');
        }
    }

    let mut consts = std::collections::BTreeMap::new();
    for raw_stmt in crate::wesl::split_wesl_module_items(&clean) {
        let trimmed = raw_stmt.trim().trim_end_matches(';').trim();
        if !trimmed.is_empty()
            && !crate::wesl::has_wesl_condcomp_attr(trimmed)
            && let Some((name, val)) =
                crate::reflect::parse_const_usize_for_dialect(trimmed, &consts)
        {
            consts.insert(name, val);
        }
    }

    let mut stmt_start = 0_usize;
    for (idx, ch) in clean.char_indices() {
        if matches!(ch, ';' | '{' | '}') {
            if let Some(stmt) = clean.get(stmt_start..idx)
                && let Some((g, b)) = parse_group_and_binding_attrs(stmt, &consts)
                && g == target.group
                && b == target.binding
            {
                return Some(byte_offset_to_line(&clean, stmt_start));
            }
            stmt_start = idx.saturating_add(1);
        }
    }
    None
}

/// Computes the 1-based line number of `offset` in `text`.
fn byte_offset_to_line(text: &str, offset: usize) -> usize {
    let clamped = offset.min(text.len());
    let prefix = text.get(..clamped).unwrap_or(text);
    let non_ws_rel = prefix.len();
    let trimmed_tail = text.get(clamped..).unwrap_or("");
    let leading_ws = trimmed_tail
        .len()
        .saturating_sub(trimmed_tail.trim_start().len());
    let effective = non_ws_rel.saturating_add(leading_ws).min(text.len());
    text.get(..effective)
        .unwrap_or(text)
        .bytes()
        .filter(|&b| b == b'\n')
        .count()
        .saturating_add(1)
}

/// Extracts `(@group(G), @binding(B))` from a comment-stripped declaration header.
fn parse_group_and_binding_attrs(
    stmt: &str,
    consts: &std::collections::BTreeMap<String, usize>,
) -> Option<(u32, u32)> {
    let group = crate::reflect::extract_attr_u32_with_consts(stmt, "group", consts)?;
    let binding = crate::reflect::extract_attr_u32_with_consts(stmt, "binding", consts)?;
    Some((group, binding))
}

/// Returns `true` if `source` contains any non-comment `var<push_constant>` or `var<immediate>`.
#[must_use]
pub(crate) fn has_wgsl_push_constants(source: &str) -> bool {
    !collect_push_constant_hits(source).is_empty()
}

/// Returns `true` if a comment-stripped MSL shader binds a `constant <Type>& ... [[buffer(N)]]`
/// or `constant <Type>* ... [[buffer(N)]]` parameter buffer.
pub(crate) fn has_msl_push_constant_buffer(source: &str) -> bool {
    let mut comments = CommentState::new();
    let mut clean = String::with_capacity(source.len());
    for line in source.lines() {
        comments.for_each_code_segment(line, |seg| {
            clean.push_str(seg);
        });
        clean.push('\n');
    }
    let mut cursor = 0_usize;
    while let Some(rel) = clean.get(cursor..).and_then(|t| t.find("[[buffer(")) {
        let attr_pos = cursor.saturating_add(rel);
        let prefix = clean.get(..attr_pos).unwrap_or("");
        let param_start = prefix.rfind([',', '(']).map_or(0, |p| p.saturating_add(1));
        if let Some(param_decl) = prefix.get(param_start..) {
            let trimmed = param_decl.trim_start();
            if trimmed
                .strip_prefix("constant")
                .is_some_and(|rest| rest.starts_with(char::is_whitespace))
            {
                return true;
            }
        }
        cursor = attr_pos.saturating_add(9);
    }
    false
}

/// Returns `true` if a comment-stripped GLSL shader contains a `layout(... push_constant ...)` block.
pub(crate) fn has_glsl_push_constant(source: &str) -> bool {
    let mut comments = CommentState::new();
    let mut clean = String::with_capacity(source.len());
    for line in source.lines() {
        comments.for_each_code_segment(line, |seg| {
            clean.push_str(seg);
        });
        clean.push('\n');
    }
    let mut cursor = 0_usize;
    while let Some(rel) = clean.get(cursor..).and_then(|t| t.find("layout")) {
        let pos = cursor.saturating_add(rel);
        let after = clean
            .get(pos.saturating_add(6)..)
            .unwrap_or("")
            .trim_start();
        if let Some(in_paren) = after.strip_prefix('(')
            && let Some(close) = in_paren.find(')')
            && let Some(qualifiers) = in_paren.get(..close)
            && qualifiers
                .split(',')
                .any(|q| q.trim() == PUSH_CONSTANT_SPELLING)
        {
            return true;
        }
        cursor = pos.saturating_add(6);
    }
    false
}

/// One non-comment `[public|private] var<push_constant>` or `var<immediate>` occurrence in a shader.
struct PushConstantHit {
    /// Byte span covering `[public|private ]var<...>` through the closing `>`.
    var_span: Range<usize>,
    /// Byte span covering the inner `push_constant` or `immediate` token.
    token_span: Range<usize>,
    /// Optional WESL visibility modifier (`"public"` or `"private"`) immediately preceding `var`.
    visibility: Option<&'static str>,
    /// `true` when the inner token is `push_constant` (needs lowering for Vulkan).
    is_push_constant: bool,
}

/// Scans `source` skipping `//` line comments and nested `/* ... */` block comments,
/// returning every `var<push_constant>` and `var<immediate>` declaration (including optional
/// internal whitespace like `var< immediate >`).
fn collect_push_constant_hits(source: &str) -> Vec<PushConstantHit> {
    let mut hits = Vec::new();
    let mut comments = CommentState::new();
    let mut line_offset = 0_usize;

    for line in source.split_inclusive('\n') {
        comments.for_each_code_span(line, |span| {
            let Some(segment) = line.get(span.clone()) else {
                return;
            };
            let abs_base = line_offset.saturating_add(span.start);
            scan_segment_for_var_spaces(segment, abs_base, &mut hits);
        });
        line_offset = line_offset.saturating_add(line.len());
    }
    hits
}

/// Scans a single comment-free slice for `var<push_constant>` / `var<immediate>` forms.
fn scan_segment_for_var_spaces(segment: &str, base: usize, hits: &mut Vec<PushConstantHit>) {
    let mut cursor = 0_usize;

    while let Some(rel) = segment.get(cursor..).and_then(|tail| tail.find(KW_VAR)) {
        let var_pos = cursor.saturating_add(rel);
        let after_var_pos = var_pos.saturating_add(KW_VAR.len());
        let before_ok = segment
            .get(..var_pos)
            .and_then(|head| head.chars().next_back())
            .is_none_or(|c| !is_identifier_char(c));

        if !before_ok {
            cursor = after_var_pos;
            continue;
        }

        let Some(tail) = segment.get(after_var_pos..) else {
            break;
        };
        let ws_len = tail
            .len()
            .saturating_sub(tail.trim_start_matches(char::is_whitespace).len());
        let open_pos = after_var_pos.saturating_add(ws_len);
        let Some(after_open) = segment
            .get(open_pos..)
            .and_then(|rest| rest.strip_prefix(ANGLE_OPEN))
        else {
            cursor = after_var_pos;
            continue;
        };
        let inner_start = open_pos.saturating_add(ANGLE_OPEN.len_utf8());
        let Some(close_rel) = after_open.find(ANGLE_CLOSE) else {
            cursor = after_var_pos;
            continue;
        };
        let Some(raw_space) = after_open.get(..close_rel) else {
            cursor = after_var_pos;
            continue;
        };
        let trimmed_start = raw_space.trim_start();
        let lead_ws = raw_space.len().saturating_sub(trimmed_start.len());
        let space = trimmed_start.trim_end();
        let close_end = inner_start
            .saturating_add(close_rel)
            .saturating_add(ANGLE_CLOSE.len_utf8());

        if space == PUSH_CONSTANT_SPELLING || space == IMMEDIATE_SPELLING {
            let (vis_start_rel, visibility) = detect_preceding_visibility(segment, var_pos);
            let tok_start = base.saturating_add(inner_start).saturating_add(lead_ws);
            let tok_end = tok_start.saturating_add(space.len());
            hits.push(PushConstantHit {
                var_span: base.saturating_add(vis_start_rel)..base.saturating_add(close_end),
                token_span: tok_start..tok_end,
                visibility,
                is_push_constant: space == PUSH_CONSTANT_SPELLING,
            });
            cursor = close_end;
        } else {
            cursor = after_var_pos;
        }
    }
}

/// Checks if `segment[..var_pos]` ends with a standalone WESL `public` or `private` modifier
/// followed by whitespace, returning `(start_pos_in_segment, Some(vis_kw))`.
fn detect_preceding_visibility(segment: &str, var_pos: usize) -> (usize, Option<&'static str>) {
    let Some(before_var) = segment.get(..var_pos) else {
        return (var_pos, None);
    };
    let trimmed_end = before_var.trim_end();
    if trimmed_end.len() == before_var.len() {
        return (var_pos, None);
    }
    for kw in [crate::wesl::KW_PUBLIC, crate::wesl::KW_PRIVATE] {
        if let Some(prefix) = trimmed_end.strip_suffix(kw) {
            let boundary_ok = prefix.is_empty()
                || prefix
                    .chars()
                    .next_back()
                    .is_some_and(|c| !is_identifier_char(c));
            if boundary_ok {
                return (prefix.len(), Some(kw));
            }
        }
    }
    (var_pos, None)
}

/// Rewrites every uncommented `var<push_constant>` to `var<immediate>` in place.
fn lower_vulkan(mut source: String) -> ExpandedShader {
    let hits = collect_push_constant_hits(&source);
    let has_push_constants = !hits.is_empty();
    for hit in hits.into_iter().rev() {
        if hit.is_push_constant {
            source.replace_range(hit.token_span, IMMEDIATE_SPELLING);
        }
    }
    ExpandedShader {
        source: Cow::Owned(source),
        has_push_constants,
    }
}

/// Checked WebGPU/WESL lowering: fails loudly when `@group(slot.group) @binding(slot.binding)`
/// is already declared in the shader.
fn lower_webgpu_checked(
    unit: &str,
    source: String,
    slot: PushConstantSlot,
    preserve_wesl_visibility: bool,
) -> Result<ExpandedShader> {
    let hits = collect_push_constant_hits(&source);
    if hits.is_empty() {
        return Ok(ExpandedShader {
            source: Cow::Owned(source),
            has_push_constants: false,
        });
    }
    if let Some(line) = find_binding_slot_line(&source, slot) {
        return Err(Error::new(
            unit,
            line,
            ErrorKind::PushConstantSlotCollision {
                group: slot.group,
                binding: slot.binding,
            },
        ));
    }
    Ok(rewrite_webgpu_hits(
        &source,
        &hits,
        slot,
        preserve_wesl_visibility,
    ))
}

/// Unchecked fallback for legacy infallible [`lower_dialect`].
fn lower_webgpu_unchecked(
    source: String,
    slot: PushConstantSlot,
    preserve_wesl_visibility: bool,
) -> ExpandedShader {
    let hits = collect_push_constant_hits(&source);
    if hits.is_empty() {
        return ExpandedShader {
            source: Cow::Owned(source),
            has_push_constants: false,
        };
    }
    rewrite_webgpu_hits(&source, &hits, slot, preserve_wesl_visibility)
}

fn rewrite_webgpu_hits(
    source: &str,
    hits: &[PushConstantHit],
    slot: PushConstantSlot,
    preserve_wesl_visibility: bool,
) -> ExpandedShader {
    let base_decl = slot.render_uniform_decl();
    let extra = hits.len().saturating_mul(base_decl.len().saturating_add(8));
    let mut out = String::with_capacity(source.len().saturating_add(extra));
    let mut cursor = 0_usize;
    for hit in hits {
        if let Some(before) = source.get(cursor..hit.var_span.start) {
            out.push_str(before);
        }
        if preserve_wesl_visibility && let Some(vis) = hit.visibility {
            out.push_str(&slot.render_uniform_decl_with_visibility(vis));
        } else {
            out.push_str(&base_decl);
        }
        cursor = hit.var_span.end;
    }
    if let Some(tail) = source.get(cursor..) {
        out.push_str(tail);
    }
    ExpandedShader {
        source: Cow::Owned(out),
        has_push_constants: true,
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::{
        ExpandedShader, PushConstantSlot, TargetDialect, lower_dialect, source_fingerprint,
        try_lower_dialect, try_lower_dialect_with_slot,
    };
    use crate::error::ErrorKind;

    const WITH_PUSH_CONSTANTS: &str = "struct Push { n: u32 }\n  var<push_constant> push: Push;\nfn f() { let push_constant_count = 1u; }\n";
    const WITHOUT_PUSH_CONSTANTS: &str = "fn f() {}\n";

    #[test]
    fn vulkan_rewrites_only_the_address_space() {
        assert_eq!(
            lower_dialect(WITH_PUSH_CONSTANTS, TargetDialect::Vulkan),
            ExpandedShader {
                source: Cow::Borrowed(
                    "struct Push { n: u32 }\n  var<immediate> push: Push;\nfn f() { let push_constant_count = 1u; }\n"
                ),
                has_push_constants: true,
            }
        );
    }

    #[test]
    fn vulkan_accepts_the_naga_spelling_and_spaced_brackets() {
        let spaced = "var< push_constant > push: Push;\n";
        assert_eq!(
            lower_dialect(spaced, TargetDialect::Vulkan).source,
            "var< immediate > push: Push;\n"
        );
        let lowered = lower_dialect("var<immediate> push: Push;\n", TargetDialect::Vulkan);
        assert!(lowered.has_push_constants);
        assert_eq!(lowered.source, "var<immediate> push: Push;\n");
    }

    #[test]
    fn webgpu_replaces_the_declaration_with_a_uniform_binding() {
        assert_eq!(
            lower_dialect(WITH_PUSH_CONSTANTS, TargetDialect::WebGpu),
            ExpandedShader {
                source: Cow::Borrowed(
                    "struct Push { n: u32 }\n  @group(1) @binding(0) var<uniform> push: Push;\nfn f() { let push_constant_count = 1u; }\n"
                ),
                has_push_constants: true,
            }
        );
        assert!(
            lower_dialect("var<immediate> push: Push;\n", TargetDialect::WebGpu).has_push_constants
        );
    }

    #[test]
    fn webgpu_detects_push_constant_slot_collision_and_supports_custom_slot() {
        let colliding = "\
struct Push { n: u32 }
@group(1) @binding(0) var<storage, read> existing: array<f32>;
var<push_constant> push: Push;
";
        let err = try_lower_dialect("test.tmpl.wgsl", colliding, TargetDialect::WebGpu)
            .expect_err("colliding @group(1) @binding(0) must fail loudly");
        assert!(matches!(
            err.kind(),
            ErrorKind::PushConstantSlotCollision {
                group: 1,
                binding: 0
            }
        ));

        let custom = try_lower_dialect_with_slot(
            "test.tmpl.wgsl",
            colliding,
            TargetDialect::WebGpu,
            PushConstantSlot {
                group: 2,
                binding: 0,
            },
        )
        .expect("explicit non-colliding slot must succeed");
        assert!(custom.has_push_constants);
        assert!(
            custom
                .source
                .contains("@group(2) @binding(0) var<uniform> push: Push;")
        );
    }

    #[test]
    fn msl_and_glsl_detect_push_constants() {
        let msl = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device float* a [[buffer(0)]], constant Params& p [[buffer(1)]]) {}\n";
        let lowered_msl = try_lower_dialect("k.tmpl.metal", msl, TargetDialect::Msl).unwrap();
        assert!(lowered_msl.has_push_constants);

        let glsl =
            "#version 460\nlayout(push_constant) uniform Push { uint n; } pc;\nvoid main() {}\n";
        let lowered_glsl = try_lower_dialect("k.tmpl.glsl", glsl, TargetDialect::Glsl).unwrap();
        assert!(lowered_glsl.has_push_constants);
    }

    #[test]
    fn source_fingerprint_normalizes_comments_crlf_and_trailing_whitespace() {
        let unix = "fn main() {\n    let x = 1u;\n}\n";
        let crlf_and_comments = "// leading comment\r\n/* block /* nested */ */\r\nfn main() {   \r\n    let x = 1u; // inline\r\n}\r\n";
        assert_eq!(
            source_fingerprint(unix),
            source_fingerprint(crlf_and_comments)
        );
        assert_ne!(
            source_fingerprint("let x = 1u;"),
            source_fingerprint("let x = 2u;")
        );
        assert_ne!(
            source_fingerprint("let/*c*/x = 1u;"),
            source_fingerprint("letx = 1u;")
        );
    }

    #[test]
    fn shaders_without_push_constants_pass_through_unchanged() {
        for dialect in [TargetDialect::Vulkan, TargetDialect::WebGpu] {
            assert_eq!(
                lower_dialect(WITHOUT_PUSH_CONSTANTS, dialect),
                ExpandedShader {
                    source: Cow::Borrowed(WITHOUT_PUSH_CONSTANTS),
                    has_push_constants: false,
                }
            );
        }
    }

    #[test]
    fn owned_sources_are_lowered_without_reallocating() {
        let source = WITH_PUSH_CONSTANTS.to_owned();
        let buffer = source.as_ptr();
        let lowered = lower_dialect(source, TargetDialect::Vulkan);
        assert_eq!(lowered.source.as_ptr(), buffer);
    }

    #[test]
    fn from_static_borrows_without_reallocating() {
        let precompiled = ExpandedShader::from_static(WITHOUT_PUSH_CONSTANTS, false);
        assert!(matches!(precompiled.source, Cow::Borrowed(_)));
        assert_eq!(
            precompiled.as_str().as_ptr(),
            WITHOUT_PUSH_CONSTANTS.as_ptr()
        );
        assert_eq!(&*precompiled, WITHOUT_PUSH_CONSTANTS);
        assert_eq!(precompiled.as_ref(), WITHOUT_PUSH_CONSTANTS);
    }

    #[test]
    fn skips_line_and_nested_block_comments_during_lowering() {
        let commented = "// var<push_constant> ignored_line: Push;\n\
                         /* outer\n\
                            /* inner var<immediate> ignored_inner: Push; */\n\
                            var<push_constant> ignored_block: Push;\n\
                         */\n\
                         fn main() {}\n";
        for dialect in [TargetDialect::Vulkan, TargetDialect::WebGpu] {
            let lowered = lower_dialect(commented, dialect);
            assert!(!lowered.has_push_constants, "{dialect:?}: {lowered:?}");
            assert_eq!(lowered.source, commented);
        }
    }

    #[test]
    fn supports_spaced_immediate_and_preserves_trailing_newline() {
        let spaced_imm = "var< immediate > push: Push;";
        let vk = lower_dialect(spaced_imm, TargetDialect::Vulkan);
        assert!(vk.has_push_constants);
        assert_eq!(vk.source, spaced_imm);

        let wgpu = lower_dialect(spaced_imm, TargetDialect::WebGpu);
        assert!(wgpu.has_push_constants);
        assert_eq!(
            wgpu.source,
            "@group(1) @binding(0) var<uniform> push: Push;"
        );
        assert!(!wgpu.source.ends_with('\n'));

        let inline_comment = "/* note */ var<push_constant> p: Push; // var<push_constant>";
        let vk_inline = lower_dialect(inline_comment, TargetDialect::Vulkan);
        assert_eq!(
            vk_inline.source,
            "/* note */ var<immediate> p: Push; // var<push_constant>"
        );
        let wgpu_inline = lower_dialect(inline_comment, TargetDialect::WebGpu);
        assert_eq!(
            wgpu_inline.source,
            "/* note */ @group(1) @binding(0) var<uniform> p: Push; // var<push_constant>"
        );
    }
}
