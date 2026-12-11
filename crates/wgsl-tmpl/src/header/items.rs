//! Frontmatter item dispatch for `types:`, `consts:`, `params:`, and `overrides:` declarations.

use std::collections::{BTreeMap, BTreeSet};

use super::{
    DEFAULT_SEPARATOR, Header, ITEM_BULLET, Section, TYPE_SEPARATOR,
    domains::{
        ParsedTypeItem, ValueTarget, coerce_referenced_value, parse_domain_binding_default,
        parse_literal_for_constraint, parse_type_or_symbolic_domain,
        parse_value_type_and_constraint,
    },
    include_stem, syntax,
};
use crate::{
    error::{Error, ErrorKind, Result},
    names::{self, Case},
    param::{
        ConstParam, OverrideParam, ScalarValue, SymbolicEnum, TypeBinding, TypeParam,
        ValueConstraint, ValueParam, format_symbolic_domain, symbolic_variant_const_name,
    },
};

/// Prefix for an explicit pipeline override numeric ID (`@id(0)`).
const OVERRIDE_ID_PREFIX: &str = "@id(";

/// Maximum valid W3C WGSL §11.2 pipeline-override constant ID (`65535`).
pub(super) const MAX_OVERRIDE_ID: u32 = u16::MAX as u32;

/// Mutable header-parse bookkeeping shared across frontmatter item declarations.
pub(super) struct ItemParseCtx<'a> {
    pub(super) declared_at: &'a mut BTreeMap<String, usize>,
    pub(super) claimed_override_ids: &'a mut BTreeSet<u32>,
    pub(super) deferred_override_ids: &'a mut Vec<(String, usize)>,
    pub(super) known: &'a BTreeMap<String, Header>,
}

impl Header {
    /// Parses and records one `- NAME = TYPE [:= DEFAULT]` item (or `- @id(N) NAME = TYPE [:= DEFAULT]`).
    pub(super) fn push_item(
        &mut self,
        unit: &str,
        line: usize,
        section: Section,
        item: &str,
        ctx: &mut ItemParseCtx<'_>,
    ) -> Result<()> {
        let (explicit_override_id, item_body) = if section == Section::Overrides {
            parse_leading_override_id(unit, line, item)?
        } else {
            (None, item)
        };

        let (declaration, default) = match item_body.split_once(DEFAULT_SEPARATOR) {
            Some((declaration, default)) => (declaration, Some(default.trim())),
            None => (item_body, None),
        };
        let Some((name, annotation)) = declaration
            .split_once(TYPE_SEPARATOR)
            .or_else(|| declaration.split_once(':'))
        else {
            return Err(syntax(
                unit,
                line,
                format!(
                    "expected `{ITEM_BULLET}NAME {TYPE_SEPARATOR} TYPE [{DEFAULT_SEPARATOR} DEFAULT]`, found {item:?}"
                ),
            ));
        };
        let name = name.trim();
        let annotation = annotation.trim();

        let case = match section {
            Section::Types => Case::Pascal,
            Section::Consts
            | Section::Params
            | Section::Overrides
            | Section::Requires
            | Section::TestDefaults
            | Section::TestMatrix => Case::ScreamingSnake,
        };
        if !case.matches(name) {
            return Err(Error::new(
                unit,
                line,
                ErrorKind::invalid_casing(name, case),
            ));
        }
        if names::is_reserved(name) {
            return Err(Error::new(
                unit,
                line,
                ErrorKind::ReservedName {
                    name: name.to_owned(),
                },
            ));
        }
        if let Some(&first_line) = ctx.declared_at.get(name) {
            return Err(Error::new(
                unit,
                line,
                ErrorKind::DuplicateDeclaration {
                    name: name.to_owned(),
                    first_line,
                },
            ));
        }
        ctx.declared_at.insert(name.to_owned(), line);

        match section {
            Section::Types => self.push_type_item(unit, line, name, annotation, default, ctx.known),
            Section::Consts => {
                self.push_const_item(unit, line, name, annotation, default, ctx.known)
            }
            Section::Overrides => {
                let raw = OverrideRaw {
                    unit,
                    line,
                    name,
                    annotation,
                    default,
                    explicit_id: explicit_override_id,
                };
                self.push_override_item(
                    raw,
                    ctx.known,
                    ctx.claimed_override_ids,
                    ctx.deferred_override_ids,
                )
            }
            Section::Params | Section::Requires | Section::TestDefaults | Section::TestMatrix => {
                self.push_value_item(unit, line, name, annotation, default, ctx.known)
            }
        }
    }

    fn push_type_item(
        &mut self,
        unit: &str,
        line: usize,
        name: &str,
        annotation: &str,
        default: Option<&str>,
        known: &BTreeMap<String, Self>,
    ) -> Result<()> {
        let domain = parse_type_or_symbolic_domain(unit, line, name, annotation, known)?;
        let (variants, struct_variants) = match domain {
            ParsedTypeItem::Symbolic(sym_variants) => {
                if default.is_some() {
                    return Err(syntax(
                        unit,
                        line,
                        format!(
                            "symbolic enum `{name}` defines a reusable type for `params:`/`consts:` and takes no `:= default`; place `:= Variant` on the `params:` or `consts:` entry instead"
                        ),
                    ));
                }
                let rust_enum = crate::reflect::ident_to_rust_pascal(name);
                if rust_enum != name {
                    return Err(syntax(
                        unit,
                        line,
                        format!(
                            "symbolic enum `{name}` uses an uppercase acronym; write `{rust_enum}` for standard Rust `UpperCamelCase`"
                        ),
                    ));
                }
                self.enums.insert(
                    name.to_owned(),
                    SymbolicEnum {
                        name: name.to_owned(),
                        variants: sym_variants,
                        line,
                    },
                );
                return Ok(());
            }
            ParsedTypeItem::GpuType(variants, struct_variants) => (variants, struct_variants),
        };
        let resolved_default = default
            .map(|raw| {
                if let Some(earlier) = self.types.get(raw)
                    && let Some(earlier_def) = earlier.default_binding()
                {
                    return parse_domain_binding_default(
                        unit,
                        line,
                        name,
                        &variants,
                        &struct_variants,
                        &earlier_def.domain_spelling(),
                    );
                }
                parse_domain_binding_default(unit, line, name, &variants, &struct_variants, raw)
            })
            .transpose()?;
        let (default_builtin, default_struct) = match resolved_default {
            Some(TypeBinding::Builtin(ty)) => (Some(ty), None),
            Some(TypeBinding::Struct(st)) => (None, Some(st)),
            None => (None, None),
        };
        self.types.insert(
            name.to_owned(),
            TypeParam {
                name: name.to_owned(),
                variants,
                struct_variants,
                default: default_builtin,
                default_struct,
                line,
            },
        );
        Ok(())
    }

    fn push_const_item(
        &mut self,
        unit: &str,
        line: usize,
        name: &str,
        annotation: &str,
        default: Option<&str>,
        known: &BTreeMap<String, Self>,
    ) -> Result<()> {
        let Some(raw) = default else {
            return Err(syntax(
                unit,
                line,
                format!(
                    "`consts:` entry `{name}` must specify a value with `{DEFAULT_SEPARATOR} VALUE` (use `params:` for caller-supplied inputs)"
                ),
            ));
        };
        let (ty, constraint) = parse_value_type_and_constraint(
            unit,
            line,
            name,
            annotation,
            &self.enums,
            &self.types,
            known,
        )?;
        self.check_symbolic_type_consistency(unit, line, &constraint)?;
        let value = self.resolve_value_initializer(
            ValueTarget {
                unit,
                line,
                name,
                ty,
                constraint: &constraint,
            },
            raw,
            known,
            InitMode::ConstDecl,
        )?;
        self.consts.insert(
            name.to_owned(),
            ConstParam {
                name: name.to_owned(),
                ty,
                constraint,
                value,
                line,
            },
        );
        Ok(())
    }

    fn push_value_item(
        &mut self,
        unit: &str,
        line: usize,
        name: &str,
        annotation: &str,
        default: Option<&str>,
        known: &BTreeMap<String, Self>,
    ) -> Result<()> {
        let (ty, constraint) = parse_value_type_and_constraint(
            unit,
            line,
            name,
            annotation,
            &self.enums,
            &self.types,
            known,
        )?;
        self.check_symbolic_type_consistency(unit, line, &constraint)?;
        let default = default
            .map(|raw| {
                self.resolve_value_initializer(
                    ValueTarget {
                        unit,
                        line,
                        name,
                        ty,
                        constraint: &constraint,
                    },
                    raw,
                    known,
                    InitMode::ParamDefault,
                )
            })
            .transpose()?;
        self.params.insert(
            name.to_owned(),
            ValueParam {
                name: name.to_owned(),
                ty,
                constraint,
                default,
                line,
            },
        );
        Ok(())
    }

    /// Resolves a `:= VALUE` (or `test-matrix:` value) on a `params:` or `consts:` declaration.
    pub(super) fn resolve_value_initializer(
        &mut self,
        target: ValueTarget<'_>,
        raw: &str,
        known: &BTreeMap<String, Self>,
        mode: InitMode,
    ) -> Result<ScalarValue> {
        let trimmed = raw.trim();
        let unit = target.unit;
        let line = target.line;

        // 1. Local `consts:` reference (and earlier defaulted `params:` when in `params:`):
        if let Some(earlier_const) = self.consts.get(trimmed) {
            let val = coerce_referenced_value(
                target,
                &earlier_const.constraint,
                earlier_const.value,
                trimmed,
                mode == InitMode::MatrixEntry,
            )?;
            self.frontmatter_used_consts.insert(trimmed.to_owned());
            return Ok(val);
        }
        if let Some(earlier_param) = self.params.get(trimmed) {
            if mode == InitMode::ConstDecl {
                return Err(syntax(
                    unit,
                    line,
                    format!(
                        "`consts:` entry `{}` cannot reference caller parameter `{trimmed}`; only literals and `consts:` may initialize a constant",
                        target.name
                    ),
                ));
            }
            if mode == InitMode::ParamDefault
                && let Some(earlier_default) = earlier_param.default
            {
                return coerce_referenced_value(
                    target,
                    &earlier_param.constraint,
                    earlier_default,
                    trimmed,
                    false,
                );
            }
        }

        // 2. Cross-template `<stem>.<CONST>` reference (matching `md-tmpl`), skipping unspaced
        // arithmetic expressions such as `TOTAL/common.TILE`, `TOTAL-common.TILE`, or `16-common.TILE`:
        if let Some((raw_stem, const_name)) = super::reload::split_cross_template_ref(trimmed)
            && !super::const_eval::is_disguised_arith_stem(self, raw_stem)
        {
            let looks_like_enum_type = raw_stem.starts_with(|c: char| c.is_ascii_uppercase());
            if self.enums.contains_key(raw_stem)
                || (looks_like_enum_type && target.constraint.symbolic_index(const_name).is_some())
            {
                return Err(syntax(
                    unit,
                    line,
                    format!(
                        "write bare variant `{const_name}` instead of qualified `{trimmed}` for `{}`",
                        target.name
                    ),
                ));
            }
            let stem = include_stem(raw_stem);
            let Some(target_header) = known.get(stem) else {
                return Err(syntax(
                    unit,
                    line,
                    format!(
                        "referenced constant `{trimmed}` stems from `{stem}`, which is not registered or known"
                    ),
                ));
            };
            if let Some(target_const) = target_header.consts.get(const_name) {
                return coerce_referenced_value(
                    target,
                    &target_const.constraint,
                    target_const.value,
                    trimmed,
                    mode == InitMode::MatrixEntry,
                );
            }
            return Err(syntax(
                unit,
                line,
                format!(
                    "template `{stem}` does not declare a constant `{const_name}` under `consts:`"
                ),
            ));
        }

        // 3. Compound constant expression (`1.0 / NORM`, `TILE_X * TILE_Y`, `N >= 64`):
        if super::const_eval::looks_like_const_expr(trimmed) {
            return super::const_eval::eval_const_initializer(self, target, trimmed, known, mode);
        }

        // 4. Direct symbolic variant or scalar literal:
        parse_literal_for_constraint(target, trimmed, mode == InitMode::MatrixEntry)
    }

    /// Ensures two cross-template symbolic enums imported under the same `PascalCase` type name in
    /// one header agree on their exact variant list.
    fn check_symbolic_type_consistency(
        &self,
        unit: &str,
        line: usize,
        constraint: &ValueConstraint,
    ) -> Result<()> {
        let ValueConstraint::Symbolic {
            type_name: Some(ty_name),
            variants,
        } = constraint
        else {
            return Ok(());
        };
        if let Some(local_en) = self.enums.get(ty_name)
            && &local_en.variants != variants
        {
            return Err(syntax(
                unit,
                line,
                format!(
                    "conflicting symbolic enum definitions for `{ty_name}`: `enum({})` vs `enum({})`",
                    local_en.domain(),
                    format_symbolic_domain(variants)
                ),
            ));
        }
        if let Some(prev) = self
            .params
            .values()
            .find_map(|p| conflicting_variants(&p.constraint, ty_name, variants))
            .or_else(|| {
                self.consts
                    .values()
                    .find_map(|c| conflicting_variants(&c.constraint, ty_name, variants))
            })
            .or_else(|| {
                self.overrides
                    .values()
                    .find_map(|ov| conflicting_variants(&ov.constraint, ty_name, variants))
            })
        {
            return Err(syntax(
                unit,
                line,
                format!(
                    "conflicting symbolic enum definitions for `{ty_name}` in the same template: `enum({})` vs `enum({})`",
                    format_symbolic_domain(prev),
                    format_symbolic_domain(variants)
                ),
            ));
        }
        Ok(())
    }

    /// Rejects frontmatter collisions between generated symbolic-enum `const <PREFIX>_<VARIANT>`
    /// names and explicit declarations or sibling symbolic enums in the same header.
    pub(super) fn validate_symbolic_const_collisions(&self, unit: &str) -> Result<()> {
        let mut claimed: BTreeMap<String, String> = BTreeMap::new();
        for decl in self.declared_names() {
            if !self.enums.contains_key(decl) {
                claimed.insert(decl.to_owned(), format!("declaration `{decl}`"));
            }
        }
        let mut check_one = |decl_name: &str, line: usize, c: &ValueConstraint| -> Result<()> {
            let ValueConstraint::Symbolic {
                type_name,
                variants,
            } = c
            else {
                return Ok(());
            };
            let owner_key = match type_name {
                Some(t) => format!("enum `{t}`"),
                None => format!("parameter `{decl_name}`"),
            };
            for v in variants {
                let cname = symbolic_variant_const_name(
                    type_name.as_deref().unwrap_or(decl_name),
                    type_name.is_some(),
                    v,
                );
                let origin = format!("{owner_key} variant `{v}`");
                if let Some(prev) = claimed.get(&cname) {
                    if prev != &origin {
                        return Err(syntax(
                            unit,
                            line,
                            format!(
                                "generated enum constant `{cname}` ({origin}) collides with {prev}"
                            ),
                        ));
                    }
                } else {
                    claimed.insert(cname, origin);
                }
            }
            Ok(())
        };
        for sym in self.enums.values() {
            let constraint = ValueConstraint::Symbolic {
                type_name: Some(sym.name.clone()),
                variants: sym.variants.clone(),
            };
            check_one(&sym.name, sym.line, &constraint)?;
        }
        for (n, c) in &self.consts {
            check_one(n, c.line, &c.constraint)?;
        }
        for (n, p) in &self.params {
            check_one(n, p.line, &p.constraint)?;
        }
        for (n, ov) in &self.overrides {
            check_one(n, ov.line, &ov.constraint)?;
        }
        Ok(())
    }

    fn push_override_item(
        &mut self,
        raw: OverrideRaw<'_>,
        known: &BTreeMap<String, Self>,
        claimed_ids: &mut BTreeSet<u32>,
        deferred_ids: &mut Vec<(String, usize)>,
    ) -> Result<()> {
        let OverrideRaw {
            unit,
            line,
            name,
            annotation,
            default,
            explicit_id,
        } = raw;
        let (ty, constraint) = parse_value_type_and_constraint(
            unit,
            line,
            name,
            annotation,
            &self.enums,
            &self.types,
            known,
        )?;
        self.check_symbolic_type_consistency(unit, line, &constraint)?;
        let id = if let Some(id) = explicit_id {
            if !claimed_ids.insert(id) {
                return Err(syntax(
                    unit,
                    line,
                    format!("duplicate override `@id({id})` on `{name}`"),
                ));
            }
            id
        } else {
            deferred_ids.push((name.to_owned(), line));
            0
        };
        let default = default
            .map(|def_raw| {
                self.resolve_value_initializer(
                    ValueTarget {
                        unit,
                        line,
                        name,
                        ty,
                        constraint: &constraint,
                    },
                    def_raw,
                    known,
                    InitMode::OverrideDefault,
                )
            })
            .transpose()?;
        self.overrides.insert(
            name.to_owned(),
            OverrideParam {
                name: name.to_owned(),
                id,
                ty,
                constraint,
                default,
                line,
            },
        );
        Ok(())
    }
}

/// Context in which [`Header::resolve_value_initializer`] resolves an initializer expression.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum InitMode {
    /// `consts: - C = T := V` (cannot reference `params:`).
    ConstDecl,
    /// `params: - P = T := V` (may reference `consts:` or earlier defaulted `params:`).
    ParamDefault,
    /// `overrides: - @id(N) OV = T := V` (may reference `consts:`, `<stem>.<CONST>`, or variants).
    OverrideDefault,
    /// `test-defaults:` / `test-matrix:` entry (may reference `consts:` or `<stem>.<CONST>`).
    MatrixEntry,
}

/// Returns an earlier conflicting symbolic variant slice when `c` names `ty_name` with different variants.
fn conflicting_variants<'a>(
    c: &'a ValueConstraint,
    ty_name: &str,
    variants: &[String],
) -> Option<&'a [String]> {
    match c {
        ValueConstraint::Symbolic {
            type_name: Some(existing),
            variants: ev,
        } if existing == ty_name && ev != variants => Some(ev.as_slice()),
        _ => None,
    }
}

/// Parsed pieces of one `overrides:` item before ID allocation and type validation.
#[derive(Clone, Copy)]
struct OverrideRaw<'a> {
    unit: &'a str,
    line: usize,
    name: &'a str,
    annotation: &'a str,
    default: Option<&'a str>,
    explicit_id: Option<u32>,
}

/// Parses an optional leading `@id(N)` attribute on an `overrides:` declaration.
fn parse_leading_override_id<'a>(
    unit: &str,
    line: usize,
    item: &'a str,
) -> Result<(Option<u32>, &'a str)> {
    let trimmed = item.trim_start();
    let Some(after_open) = trimmed.strip_prefix(OVERRIDE_ID_PREFIX) else {
        return Ok((None, item));
    };
    let Some((raw_id, rest)) = after_open.split_once(')') else {
        return Err(syntax(
            unit,
            line,
            format!("unterminated `@id(...)` attribute in {item:?}"),
        ));
    };
    let id = raw_id.trim().parse::<u32>().map_err(|_err| {
        syntax(
            unit,
            line,
            format!(
                "invalid override `@id({raw_id})`: expected non-negative integer in `0..={MAX_OVERRIDE_ID}`"
            ),
        )
    })?;
    if id > MAX_OVERRIDE_ID {
        return Err(syntax(
            unit,
            line,
            format!(
                "override `@id({id})` exceeds W3C WGSL maximum `{MAX_OVERRIDE_ID}` (`u16::MAX`)"
            ),
        ));
    }
    Ok((Some(id), rest.trim_start()))
}
