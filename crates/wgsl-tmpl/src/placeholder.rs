//! `{{NAME}}` interpolation, which exists for exactly one construct: `//!panic`.
//!
//! Declared parameters are lowered to native WGSL `alias` and `const` declarations, so a
//! shader body refers to them by their plain identifier and never needs textual pasting.
//! A panic message is the one place with no WGSL to lower into — it is a diagnostic
//! string, read by a human, and it is far more useful when it can name the values that
//! made expansion fail.
//!
//! Everywhere else `{{` is a hard error ([`reject`]), which is what keeps the "declared
//! parameters are real identifiers" rule from decaying back into string substitution.

use std::collections::BTreeMap;

use crate::{
    error::{Error, ErrorKind, Result},
    names::is_identifier,
};

/// Opens an interpolation.
const PLACEHOLDER_OPEN: &str = "{{";

/// Closes an interpolation.
const PLACEHOLDER_CLOSE: &str = "}}";

/// Joins names when the in-scope list is rendered into a diagnostic.
const NAME_SEPARATOR: &str = ", ";

/// Stands in for an empty name list in a diagnostic.
const NOTHING_AVAILABLE: &str = "none";

/// One `{{NAME}}` found in a text, with the text that preceded it.
struct Found<'a> {
    /// Literal text before the placeholder.
    before: &'a str,
    /// The trimmed placeholder name.
    name: &'a str,
    /// Text following the closing braces, not yet scanned.
    rest: &'a str,
}

/// Finds the first `{{NAME}}` in `text`, or `Ok(None)` if there is none.
fn next<'a>(unit: &str, line: usize, text: &'a str) -> Result<Option<Found<'a>>> {
    let Some(open) = text.find(PLACEHOLDER_OPEN) else {
        return Ok(None);
    };
    let before = text.get(..open).unwrap_or("");
    let after = text
        .get(open.wrapping_add(PLACEHOLDER_OPEN.len())..)
        .unwrap_or("");

    let Some((raw, rest)) = after.split_once(PLACEHOLDER_CLOSE) else {
        return Err(Error::new(unit, line, ErrorKind::UnterminatedPlaceholder));
    };
    let name = raw.trim();
    if name.is_empty() {
        return Err(Error::new(unit, line, ErrorKind::EmptyPlaceholder));
    }
    if !is_identifier(name) {
        return Err(Error::new(
            unit,
            line,
            ErrorKind::InvalidPlaceholder {
                name: name.to_owned(),
            },
        ));
    }
    Ok(Some(Found { before, name, rest }))
}

/// Rejects a `}}` in text that lies outside any `{{…}}`.
///
/// Only sound for panic messages. A shader body is WGSL, where `}}` legitimately closes
/// two nested blocks; the body is protected instead by [`reject`], which bans the opener.
fn reject_stray_close(unit: &str, line: usize, text: &str) -> Result<()> {
    if text.contains(PLACEHOLDER_CLOSE) {
        return Err(Error::new(unit, line, ErrorKind::StrayPlaceholderClose));
    }
    Ok(())
}

/// Replaces every `{{NAME}}` in `text` with its bound value.
///
/// # Errors
///
/// Returns an [`Error`] if a placeholder is malformed or names something not in `values`.
pub(crate) fn interpolate(
    unit: &str,
    line: usize,
    text: &str,
    values: &BTreeMap<String, String>,
) -> Result<String> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(found) = next(unit, line, rest)? {
        reject_stray_close(unit, line, found.before)?;
        out.push_str(found.before);
        let value = values.get(found.name).ok_or_else(|| {
            Error::new(
                unit,
                line,
                ErrorKind::UnboundPanicPlaceholder {
                    name: found.name.to_owned(),
                    available: render_names(values.keys()),
                },
            )
        })?;
        out.push_str(value);
        rest = found.rest;
    }
    reject_stray_close(unit, line, rest)?;
    out.push_str(rest);
    Ok(out)
}

/// Rejects any `{{NAME}}` in `text`, which is only legal inside a `//!panic` message.
///
/// # Errors
///
/// Returns [`ErrorKind::PlaceholderOutsidePanic`] for the first placeholder found, or a
/// malformed-placeholder error if the braces do not close.
pub(crate) fn reject(unit: &str, line: usize, text: &str) -> Result<()> {
    match next(unit, line, text)? {
        Some(found) => Err(Error::new(
            unit,
            line,
            ErrorKind::PlaceholderOutsidePanic {
                name: found.name.to_owned(),
            },
        )),
        None => Ok(()),
    }
}

/// Visits the well-formed placeholder names in `text`, ignoring malformed ones.
///
/// Used by the unused-declaration check, which asks only whether a name is mentioned;
/// malformed placeholders are reported by [`interpolate`] at expansion time.
pub(crate) fn for_each_name<'a>(text: &'a str, visit: &mut impl FnMut(&'a str)) {
    let mut rest = text;
    while let Ok(Some(hit)) = next(NAME_SCAN_UNIT, 0, rest) {
        visit(hit.name);
        rest = hit.rest;
    }
}

/// Unit reported by [`for_each_name`], which cannot fail and therefore never surfaces it.
const NAME_SCAN_UNIT: &str = "";

/// Formats a name list for a diagnostic, or [`NOTHING_AVAILABLE`] when it is empty.
pub(crate) fn render_names<S: AsRef<str>>(names: impl IntoIterator<Item = S>) -> String {
    let list: Vec<String> = names
        .into_iter()
        .map(|name| name.as_ref().to_owned())
        .collect();
    if list.is_empty() {
        NOTHING_AVAILABLE.to_owned()
    } else {
        list.join(NAME_SEPARATOR)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{for_each_name, interpolate, reject, render_names};
    use crate::error::ErrorKind;

    fn values() -> BTreeMap<String, String> {
        core::iter::once(("WORKGROUP_SIZE".to_owned(), "256u".to_owned())).collect()
    }

    #[test]
    fn interpolates_bound_names_into_a_panic_message() {
        assert_eq!(
            interpolate("<u>", 1, "size {{WORKGROUP_SIZE}} is odd", &values()).unwrap(),
            "size 256u is odd"
        );
        assert_eq!(interpolate("<u>", 1, "plain", &values()).unwrap(), "plain");
    }

    #[test]
    fn rejects_unbound_and_malformed_placeholders() {
        let failure = |text: &str| interpolate("<u>", 1, text, &values()).unwrap_err();
        assert!(matches!(
            failure("{{MISSING}}").kind(),
            ErrorKind::UnboundPanicPlaceholder { name, .. } if name == "MISSING"
        ));
        assert!(matches!(
            failure("{{OPEN").kind(),
            ErrorKind::UnterminatedPlaceholder
        ));
        assert!(matches!(
            failure("{{}}").kind(),
            ErrorKind::EmptyPlaceholder
        ));
        assert!(matches!(
            failure("{{ A B }}").kind(),
            ErrorKind::InvalidPlaceholder { name } if name == "A B"
        ));
        assert!(matches!(
            failure("{{123}}").kind(),
            ErrorKind::InvalidPlaceholder { name } if name == "123"
        ));
        assert!(matches!(
            failure("{{0abc}}").kind(),
            ErrorKind::InvalidPlaceholder { name } if name == "0abc"
        ));
        assert!(matches!(
            failure("}} {{WORKGROUP_SIZE}}").kind(),
            ErrorKind::StrayPlaceholderClose
        ));
    }

    #[test]
    fn placeholders_outside_a_panic_are_a_hard_error() {
        assert!(matches!(
            reject("<u>", 1, "@workgroup_size({{WORKGROUP_SIZE}})")
                .unwrap_err()
                .kind(),
            ErrorKind::PlaceholderOutsidePanic { name } if name == "WORKGROUP_SIZE"
        ));
        reject("<u>", 1, "@workgroup_size(WORKGROUP_SIZE)").unwrap();
    }

    fn names(text: &str) -> Vec<&str> {
        let mut found = Vec::new();
        for_each_name(text, &mut |name| found.push(name));
        found
    }

    #[test]
    fn collects_names_and_renders_diagnostic_lists() {
        assert_eq!(names("a {{X}} b {{Y}}"), ["X", "Y"]);
        assert_eq!(names("none here"), Vec::<&str>::new());
        assert_eq!(render_names(["A", "B"]), "A, B");
        assert_eq!(render_names(Vec::<&str>::new()), "none");
    }
}
