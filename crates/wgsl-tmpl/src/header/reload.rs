//! Frontmatter YAML `#` comment stripping, cross-template ref splitting, and hot-reload contract checks.

use super::{Header, include_stem, syntax};
use crate::{
    error::{Error, ErrorKind, ROOT_UNIT, Result},
    names::is_identifier,
};

/// Closing token of the enclosing WGSL/WESL/MSL/GLSL `/*! ... */` block comment.
const BLOCK_COMMENT_CLOSE: &str = "*/";

/// Strips a full-line `# ...` or whitespace-preceded trailing ` # ...` YAML comment from a
/// frontmatter line while preserving `#` inside YAML single- or double-quoted scalars.
///
/// Delegates YAML 1.2 quote-aware comment scanning to [`tmpl_core::yaml::split_frontmatter_line_comment`]
/// and additionally rejects `*/` anywhere on a frontmatter line (including inside comments) so raw
/// shader parsers never close `/*! ... */` early.
pub(super) fn strip_yaml_comment<'a>(unit: &str, line_no: usize, line: &'a str) -> Result<&'a str> {
    let trimmed = line.trim();
    if trimmed.contains(BLOCK_COMMENT_CLOSE) {
        return Err(syntax(
            unit,
            line_no,
            format!(
                "frontmatter line cannot contain `{BLOCK_COMMENT_CLOSE}`, which closes the enclosing `/*! ... */` block comment"
            ),
        ));
    }
    Ok(tmpl_core::yaml::split_frontmatter_line_comment(trimmed).0)
}

/// Pure, infallible counterpart to [`strip_yaml_comment`] for lightweight dependency-stem scans.
#[must_use]
pub(super) fn strip_yaml_comment_lossy(line: &str) -> &str {
    match strip_yaml_comment(ROOT_UNIT, 0, line) {
        Ok(s) => s,
        Err(err) => {
            tracing::trace!("wgsl-tmpl: frontmatter comment scan fallback: {err}");
            line.trim()
        }
    }
}

/// Splits a cross-template reference token (`common.Scalar`, `./palette.BlendMode`,
/// `../shared/3d_lut.LUMA_R`) into `(raw_stem, item_name)`, rejecting numeric literals such as
/// `1.0`, `1.E5`, and `0x1.P2`.
#[must_use]
pub(super) fn split_cross_template_ref(token: &str) -> Option<(&str, &str)> {
    let trimmed = token.trim();
    if trimmed.contains('(') || trimmed.contains(char::is_whitespace) {
        return None;
    }
    let (raw_stem, raw_name) = trimmed.rsplit_once('.')?;
    let raw_stem = raw_stem.trim();
    let raw_name = raw_name.trim();
    if raw_stem.is_empty()
        || raw_name.is_empty()
        || !raw_name.starts_with(|c: char| c.is_ascii_uppercase())
        || !is_identifier(raw_name)
    {
        return None;
    }
    let unsigned = raw_stem.strip_prefix(['+', '-']).unwrap_or(raw_stem);
    let is_numeric_prefix = (!unsigned.is_empty() && unsigned.bytes().all(|b| b.is_ascii_digit()))
        || unsigned
            .strip_prefix("0x")
            .or_else(|| unsigned.strip_prefix("0X"))
            .is_some_and(|h| !h.is_empty() && h.bytes().all(|b| b.is_ascii_hexdigit()));
    if is_numeric_prefix || include_stem(raw_stem).is_empty() {
        return None;
    }
    Some((raw_stem, raw_name))
}

impl Header {
    /// Verifies that a hot-reloaded template's compile-time declaration contract (`name:`,
    /// `webgpu-push-slot:`, `types:`, `params:`, and `overrides:`) is compatible with `expected`
    /// (matching `md-tmpl`'s `validate_template` contract).
    ///
    /// Editing the shader body, directives, `#` comments, `description:`, `consts:`, `:= default`
    /// values, `test-defaults:`, or `test-matrix:` is permitted; mutating `name:`,
    /// `webgpu-push-slot:`, `types:`, `params:`, or `overrides:` fails with
    /// [`ErrorKind::DeclarationsMutated`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::DeclarationsMutated`] naming the first incompatible change.
    pub fn validate_contract_against(&self, expected: &Self) -> Result<()> {
        let unit = self.name().unwrap_or(ROOT_UNIT);
        let mutated = |line: usize, details: String| {
            Err(Error::new(
                unit,
                line,
                ErrorKind::DeclarationsMutated { details },
            ))
        };

        if let (Some(exp_name), Some(got_name)) = (expected.name(), self.name())
            && exp_name != got_name
        {
            return mutated(
                1,
                format!("template `name:` changed from `{exp_name}` to `{got_name}`"),
            );
        }

        if self.webgpu_push_slot != expected.webgpu_push_slot {
            return mutated(
                self.end_line,
                format!(
                    "`webgpu-push-slot:` changed from `{:?}` to `{:?}`",
                    expected.webgpu_push_slot, self.webgpu_push_slot
                ),
            );
        }

        let missing_types: Vec<&str> = expected
            .types
            .keys()
            .filter(|k| !self.types.contains_key(*k))
            .map(String::as_str)
            .collect();
        let added_types: Vec<&str> = self
            .types
            .keys()
            .filter(|k| !expected.types.contains_key(*k))
            .map(String::as_str)
            .collect();
        if !missing_types.is_empty() || !added_types.is_empty() {
            return mutated(
                self.end_line,
                format!(
                    "`types:` changed (removed {missing_types:?}, added {added_types:?}); edit the template body or `consts:`, not `types:`"
                ),
            );
        }
        for (name, exp_tp) in &expected.types {
            if let Some(got_tp) = self.types.get(name)
                && !got_tp.same_domain(exp_tp)
            {
                return mutated(
                    got_tp.line,
                    format!(
                        "type parameter `{name}` domain changed from `{}` to `{}`",
                        exp_tp.domain_enum(),
                        got_tp.domain_enum()
                    ),
                );
            }
        }

        for (name, exp_en) in &expected.enums {
            match self.enums.get(name) {
                None => {
                    return mutated(
                        self.end_line,
                        format!("symbolic enum `{name}` was removed from `types:`"),
                    );
                }
                Some(got_en) if got_en.variants != exp_en.variants => {
                    return mutated(
                        got_en.line,
                        format!(
                            "symbolic enum `{name}` variants changed from `{}` to `{}`",
                            exp_en.domain_enum(),
                            got_en.domain_enum()
                        ),
                    );
                }
                Some(_) => {}
            }
        }

        let missing_params: Vec<&str> = expected
            .params
            .keys()
            .filter(|k| !self.params.contains_key(*k))
            .map(String::as_str)
            .collect();
        let added_params: Vec<&str> = self
            .params
            .keys()
            .filter(|k| !expected.params.contains_key(*k))
            .map(String::as_str)
            .collect();
        if !missing_params.is_empty() || !added_params.is_empty() {
            return mutated(
                self.end_line,
                format!(
                    "`params:` changed (removed {missing_params:?}, added {added_params:?}); edit the template body or `consts:`, not `params:`"
                ),
            );
        }
        for (name, exp_vp) in &expected.params {
            if let Some(got_vp) = self.params.get(name)
                && (got_vp.ty != exp_vp.ty || got_vp.constraint != exp_vp.constraint)
            {
                return mutated(
                    got_vp.line,
                    format!(
                        "parameter `{name}` type changed from `{}` to `{}`",
                        exp_vp.type_description(),
                        got_vp.type_description()
                    ),
                );
            }
        }

        let missing_ov: Vec<&str> = expected
            .overrides
            .keys()
            .filter(|k| !self.overrides.contains_key(*k))
            .map(String::as_str)
            .collect();
        let added_ov: Vec<&str> = self
            .overrides
            .keys()
            .filter(|k| !expected.overrides.contains_key(*k))
            .map(String::as_str)
            .collect();
        if !missing_ov.is_empty() || !added_ov.is_empty() {
            return mutated(
                self.end_line,
                format!(
                    "`overrides:` changed (removed {missing_ov:?}, added {added_ov:?}); the `overrides:` contract must stay unchanged on hot-reload"
                ),
            );
        }
        for (name, exp_ov) in &expected.overrides {
            if let Some(got_ov) = self.overrides.get(name)
                && (got_ov.id != exp_ov.id
                    || got_ov.ty != exp_ov.ty
                    || got_ov.constraint != exp_ov.constraint)
            {
                return mutated(
                    got_ov.line,
                    format!(
                        "override `{name}` changed from `@id({}) {}` to `@id({}) {}`",
                        exp_ov.id,
                        exp_ov.type_description(),
                        got_ov.id,
                        got_ov.type_description(),
                    ),
                );
            }
        }

        Ok(())
    }
}
