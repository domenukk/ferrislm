//! Parsing and validation of `test-defaults:` and `test-matrix:` frontmatter sections.

use std::collections::BTreeMap;

use super::{
    DEFAULT_SEPARATOR, DIAGNOSTIC_SEPARATOR, Header, ITEM_BULLET, KEY_SEPARATOR, LIST_SEPARATOR,
    TYPE_SEPARATOR, TestPoint,
    domains::{ValueTarget, parse_domain_binding_default},
    items::InitMode,
    syntax, unquote,
};
use crate::{
    error::{Error, ErrorKind, Result},
    param::{ScalarValue, TypeBinding, WgslType},
};

/// Opens a `test-matrix:` map item: `- { Scalar: f16, WORKGROUP_SIZE: 64 }`.
const MATRIX_POINT_OPEN: char = '{';

/// Closes a `test-matrix:` map item.
const MATRIX_POINT_CLOSE: char = '}';

struct PointAccum<'a> {
    types: &'a mut BTreeMap<String, WgslType>,
    struct_types: &'a mut BTreeMap<String, String>,
    enums: &'a mut BTreeMap<String, String>,
    params: &'a mut BTreeMap<String, ScalarValue>,
}

/// Splits a `test-defaults:` item into `(key, value)` supporting `:=`, `:`, and `=` without
/// accidentally splitting inside comparison operators (`- BIG: N >= 64`).
pub(super) fn split_test_default_item(item: &str) -> Option<(&str, &str)> {
    let trimmed = item.trim_start();
    let ident_end = trimmed
        .find(|c: char| !crate::names::is_identifier_char(c))
        .unwrap_or(trimmed.len());
    if ident_end == 0 {
        return None;
    }
    let key = &trimmed[..ident_end];
    let after = trimmed[ident_end..].trim_start();
    let val = after
        .strip_prefix(DEFAULT_SEPARATOR)
        .or_else(|| after.strip_prefix(KEY_SEPARATOR))
        .or_else(|| after.strip_prefix(TYPE_SEPARATOR))?;
    Some((key, val))
}

impl Header {
    fn bind_key_value(
        &mut self,
        unit: &str,
        line: usize,
        key: &str,
        raw_value: &str,
        known: &BTreeMap<String, Self>,
        acc: &mut PointAccum<'_>,
    ) -> Result<()> {
        if let Some(tp) = self.types.get(key) {
            let bound = parse_domain_binding_default(
                unit,
                line,
                key,
                &tp.variants,
                &tp.struct_variants,
                raw_value,
            )?;
            match bound {
                TypeBinding::Builtin(ty) => {
                    acc.types.insert(key.to_owned(), ty);
                }
                TypeBinding::Struct(st) => {
                    acc.struct_types.insert(key.to_owned(), st);
                }
            }
        } else if let Some((vp_ty, vp_constraint)) = self
            .params
            .get(key)
            .map(|vp| (vp.ty, vp.constraint.clone()))
        {
            let bound = self.resolve_value_initializer(
                ValueTarget {
                    unit,
                    line,
                    name: key,
                    ty: vp_ty,
                    constraint: &vp_constraint,
                },
                raw_value,
                known,
                InitMode::MatrixEntry,
            )?;
            if let Some(var_name) = vp_constraint.symbolic_variant(bound) {
                acc.enums.insert(key.to_owned(), var_name.to_owned());
            }
            acc.params.insert(key.to_owned(), bound);
        } else if self.consts.contains_key(key) {
            return Err(syntax(
                unit,
                line,
                format!(
                    "`{key}` is declared under `consts:` (immutable constant) and cannot be overridden in `test-defaults:` or `test-matrix:`"
                ),
            ));
        } else {
            return Err(Error::new(
                unit,
                line,
                ErrorKind::UnknownBinding {
                    name: key.to_owned(),
                    declared: self.caller_param_names().join(DIAGNOSTIC_SEPARATOR),
                },
            ));
        }
        Ok(())
    }

    /// Parses and validates `test-defaults:` entries (`- NAME = VALUE` or `- NAME := VALUE`).
    pub(super) fn parse_test_defaults(
        &mut self,
        unit: &str,
        raw_items: &[(usize, String)],
        known: &BTreeMap<String, Self>,
    ) -> Result<(BTreeMap<String, TypeBinding>, BTreeMap<String, ScalarValue>)> {
        let mut builtin_defaults = BTreeMap::new();
        let mut struct_defaults = BTreeMap::new();
        let mut enum_defaults = BTreeMap::new();
        let mut param_defaults = BTreeMap::new();

        for &(line, ref item) in raw_items {
            let Some((raw_key, raw_val)) = split_test_default_item(item) else {
                return Err(syntax(
                    unit,
                    line,
                    format!(
                        "expected `{ITEM_BULLET}NAME = VALUE` inside `test-defaults:`, found {item:?}"
                    ),
                ));
            };
            let key = raw_key.trim();
            let val = unquote(raw_val.trim());

            if builtin_defaults.contains_key(key)
                || struct_defaults.contains_key(key)
                || param_defaults.contains_key(key)
            {
                return Err(syntax(
                    unit,
                    line,
                    format!("duplicate binding `{key}` in `test-defaults:`"),
                ));
            }

            let mut acc = PointAccum {
                types: &mut builtin_defaults,
                struct_types: &mut struct_defaults,
                enums: &mut enum_defaults,
                params: &mut param_defaults,
            };
            self.bind_key_value(unit, line, key, val, known, &mut acc)?;
        }

        let mut type_defaults = BTreeMap::new();
        for (k, v) in builtin_defaults {
            type_defaults.insert(k, TypeBinding::Builtin(v));
        }
        for (k, v) in struct_defaults {
            type_defaults.insert(k, TypeBinding::Struct(v));
        }

        Ok((type_defaults, param_defaults))
    }

    /// Parses and validates one `- { KEY: VALUE, ... }` entry in `test-matrix:`.
    pub(super) fn parse_test_point(
        &mut self,
        unit: &str,
        line: usize,
        item: &str,
        test_type_defaults: &BTreeMap<String, TypeBinding>,
        test_param_defaults: &BTreeMap<String, ScalarValue>,
        known: &BTreeMap<String, Self>,
    ) -> Result<TestPoint> {
        let Some(inner) = item
            .strip_prefix(MATRIX_POINT_OPEN)
            .and_then(|rest| rest.strip_suffix(MATRIX_POINT_CLOSE))
        else {
            return Err(syntax(
                unit,
                line,
                format!(
                    "expected `{ITEM_BULLET}{MATRIX_POINT_OPEN} KEY: VALUE, ... {MATRIX_POINT_CLOSE}`, found {item:?}"
                ),
            ));
        };

        let mut point = TestPoint {
            types: BTreeMap::new(),
            struct_types: BTreeMap::new(),
            enums: BTreeMap::new(),
            params: BTreeMap::new(),
            line,
        };

        for pair in inner.split(LIST_SEPARATOR).map(str::trim) {
            if pair.is_empty() {
                continue;
            }
            let Some((key, raw_value)) = pair.split_once(KEY_SEPARATOR) else {
                return Err(syntax(
                    unit,
                    line,
                    format!("expected `KEY: VALUE` inside `test-matrix:`, found {pair:?}"),
                ));
            };
            let key = key.trim();
            let raw_value = unquote(raw_value.trim());

            if point.types.contains_key(key)
                || point.struct_types.contains_key(key)
                || point.params.contains_key(key)
            {
                return Err(syntax(
                    unit,
                    line,
                    format!("duplicate binding `{key}` in `test-matrix:` point"),
                ));
            }

            let mut acc = PointAccum {
                types: &mut point.types,
                struct_types: &mut point.struct_types,
                enums: &mut point.enums,
                params: &mut point.params,
            };
            self.bind_key_value(unit, line, key, raw_value, known, &mut acc)?;
        }

        self.fill_point_defaults(
            unit,
            line,
            &mut point,
            test_type_defaults,
            test_param_defaults,
        )?;
        Ok(point)
    }

    fn fill_point_defaults(
        &self,
        unit: &str,
        line: usize,
        point: &mut TestPoint,
        test_type_defaults: &BTreeMap<String, TypeBinding>,
        test_param_defaults: &BTreeMap<String, ScalarValue>,
    ) -> Result<()> {
        for (name, tp) in &self.types {
            if !point.types.contains_key(name) && !point.struct_types.contains_key(name) {
                let fallback = test_type_defaults
                    .get(name)
                    .cloned()
                    .or_else(|| tp.default_binding());
                match fallback {
                    Some(TypeBinding::Builtin(ty)) => {
                        point.types.insert(name.clone(), ty);
                    }
                    Some(TypeBinding::Struct(st)) => {
                        point.struct_types.insert(name.clone(), st);
                    }
                    None => {
                        return Err(Error::new(
                            unit,
                            line,
                            ErrorKind::MissingBinding {
                                name: name.clone(),
                                expected: tp.domain_enum(),
                            },
                        ));
                    }
                }
            }
        }

        for (name, vp) in &self.params {
            if !point.params.contains_key(name) {
                if let Some(&default) = test_param_defaults.get(name).or(vp.default.as_ref()) {
                    if let Some(var_name) = vp.constraint.symbolic_variant(default) {
                        point.enums.insert(name.clone(), var_name.to_owned());
                    }
                    point.params.insert(name.clone(), default);
                } else {
                    return Err(Error::new(
                        unit,
                        line,
                        ErrorKind::MissingBinding {
                            name: name.clone(),
                            expected: vp.type_description(),
                        },
                    ));
                }
            }
        }

        Ok(())
    }
}
