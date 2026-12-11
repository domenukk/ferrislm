//! Finite-domain satisfiability analysis and shared `match ... case ...` evaluation.

use std::collections::{BTreeMap, BTreeSet};

use super::{Bindings, Condition, MAX_FINITE_PRODUCT_STATES, Resolution};
use crate::{
    error::ErrorKind,
    header::Header,
    param::{
        DOMAIN_STRUCT_PREFIX, ScalarType, ScalarValue, TypeBinding, ValueConstraint, WgslType,
        WgslTypeSet, format_full_domain, format_symbolic_domain, format_value_domain,
    },
    placeholder::render_names,
};

/// Active binding supplied when evaluating a boolean `match <param> case <variants>` expression.
#[derive(Clone, Copy)]
pub(crate) enum MatchSubject<'a> {
    /// Static type-checking pass: verify parameter & variants without a bound value.
    Unbound,
    /// Bound built-in [`WgslType`].
    BuiltinType(WgslType),
    /// Bound user-defined `struct` identifier.
    StructType(&'a str),
    /// Bound scalar value (`u32`/`i32` enum or symbolic `0..N` discriminant).
    Value(ScalarValue),
}

/// Validates and evaluates `match <param> case <variants>` against `header` and `subject`.
pub(crate) fn eval_match_against_header(
    header: &Header,
    param: &str,
    variants: &[&str],
    subject: MatchSubject<'_>,
) -> Result<bool, ErrorKind> {
    if let Some(tp) = header.types.get(param) {
        let mut covered = WgslTypeSet::default();
        let mut covered_structs = vec![false; tp.struct_variants.len()];
        let mut matched = false;
        for &raw in variants {
            let struct_cand = raw
                .strip_prefix(DOMAIN_STRUCT_PREFIX)
                .filter(|r| r.starts_with(char::is_whitespace))
                .map_or(raw, str::trim);
            if let Some(idx) = tp.struct_variants.iter().position(|s| s == struct_cand) {
                if covered_structs.get(idx).copied().unwrap_or(false) {
                    return Err(ErrorKind::DuplicateMatchVariant {
                        param: param.to_owned(),
                        variant: struct_cand.to_owned(),
                    });
                }
                if let Some(slot) = covered_structs.get_mut(idx) {
                    *slot = true;
                }
                if matches!(subject, MatchSubject::StructType(s) if s == struct_cand) {
                    matched = true;
                }
                continue;
            }
            let Ok(ty) = raw.parse::<WgslType>() else {
                return Err(ErrorKind::UnknownMatchVariant {
                    param: param.to_owned(),
                    variant: raw.to_owned(),
                    expected: format_full_domain(&tp.variants, &tp.struct_variants),
                });
            };
            if !tp.variants.contains(&ty) {
                return Err(ErrorKind::UnknownMatchVariant {
                    param: param.to_owned(),
                    variant: raw.to_owned(),
                    expected: format_full_domain(&tp.variants, &tp.struct_variants),
                });
            }
            if covered.contains(ty) {
                return Err(ErrorKind::DuplicateMatchVariant {
                    param: param.to_owned(),
                    variant: raw.to_owned(),
                });
            }
            covered.insert(ty);
            if matches!(subject, MatchSubject::BuiltinType(b) if b == ty) {
                matched = true;
            }
        }
        return Ok(matches!(subject, MatchSubject::Unbound) || matched);
    }

    if let Some(constraint) = header.value_constraint_of(param) {
        match constraint {
            ValueConstraint::Symbolic {
                variants: domain, ..
            } => {
                let mut covered = vec![false; domain.len()];
                let mut matched = false;
                for &raw in variants {
                    let Some(idx) = domain.iter().position(|v| v == raw) else {
                        return Err(ErrorKind::UnknownMatchVariant {
                            param: param.to_owned(),
                            variant: raw.to_owned(),
                            expected: format_symbolic_domain(domain),
                        });
                    };
                    if covered.get(idx).copied().unwrap_or(false) {
                        return Err(ErrorKind::DuplicateMatchVariant {
                            param: param.to_owned(),
                            variant: raw.to_owned(),
                        });
                    }
                    if let Some(slot) = covered.get_mut(idx) {
                        *slot = true;
                    }
                    if let MatchSubject::Value(ScalarValue::U32(d)) = subject
                        && crate::param::u32_to_usize_opt(d) == Some(idx)
                    {
                        matched = true;
                    }
                }
                return Ok(matches!(subject, MatchSubject::Unbound) || matched);
            }
            ValueConstraint::Enum(domain) => {
                let ty = header.params.get(param).map_or_else(
                    || header.consts.get(param).map_or(ScalarType::U32, |c| c.ty),
                    |p| p.ty,
                );
                let mut covered = vec![false; domain.len()];
                let mut matched = false;
                for &raw in variants {
                    let Ok(parsed) = ty.parse_value(raw) else {
                        return Err(ErrorKind::UnknownMatchVariant {
                            param: param.to_owned(),
                            variant: raw.to_owned(),
                            expected: format_value_domain(domain),
                        });
                    };
                    let Some(idx) = domain.iter().position(|&v| v == parsed) else {
                        return Err(ErrorKind::UnknownMatchVariant {
                            param: param.to_owned(),
                            variant: raw.to_owned(),
                            expected: format_value_domain(domain),
                        });
                    };
                    if covered.get(idx).copied().unwrap_or(false) {
                        return Err(ErrorKind::DuplicateMatchVariant {
                            param: param.to_owned(),
                            variant: raw.to_owned(),
                        });
                    }
                    if let Some(slot) = covered.get_mut(idx) {
                        *slot = true;
                    }
                    if matches!(subject, MatchSubject::Value(b) if b == parsed) {
                        matched = true;
                    }
                }
                return Ok(matches!(subject, MatchSubject::Unbound) || matched);
            }
            ValueConstraint::Unconstrained | ValueConstraint::Range { .. } => {}
        }
    }

    let is_matchable = |c: &ValueConstraint| {
        matches!(
            c,
            ValueConstraint::Enum(_) | ValueConstraint::Symbolic { .. }
        )
    };
    let declared = header
        .types
        .keys()
        .map(String::as_str)
        .chain(
            header
                .consts
                .iter()
                .filter_map(|(k, c)| is_matchable(&c.constraint).then_some(k.as_str())),
        )
        .chain(
            header
                .params
                .iter()
                .filter_map(|(k, p)| is_matchable(&p.constraint).then_some(k.as_str())),
        );
    Err(ErrorKind::UndeclaredTypeParam {
        name: param.to_owned(),
        declared: render_names(declared),
    })
}

#[derive(Clone)]
enum DomainAtom {
    Scalar(ScalarValue),
    Type(TypeBinding),
}

/// Checks whether the conjunction of `must_be_true` and `!must_be_false` is satisfiable over the
/// finite declared domains of all referenced `types:`, `consts:`, and `params:`.
pub(crate) fn is_branch_satisfiable(
    header: &Header,
    must_be_true: &[&Condition<'_>],
    must_be_false: &[&Condition<'_>],
) -> Option<bool> {
    let mut names: BTreeSet<&str> = BTreeSet::new();
    for cond in must_be_true.iter().chain(must_be_false.iter()) {
        cond.for_each_param(&mut |name| {
            names.insert(name);
        });
    }
    if names.is_empty() {
        return None;
    }

    let mut domains: Vec<(&str, Vec<DomainAtom>)> = Vec::with_capacity(names.len());
    let mut arities: Vec<usize> = Vec::with_capacity(names.len());
    let mut total_states = 1_usize;
    for name in names {
        let domain: Vec<DomainAtom> = if let Some(tp) = header.types.get(name) {
            tp.all_bindings()
                .into_iter()
                .map(DomainAtom::Type)
                .collect()
        } else if let Some(c) = header.consts.get(name) {
            crate::param::finite_domain_of(c.ty, &c.constraint)?
                .into_iter()
                .map(DomainAtom::Scalar)
                .collect()
        } else {
            header
                .params
                .get(name)?
                .finite_domain()?
                .into_iter()
                .map(DomainAtom::Scalar)
                .collect()
        };
        if domain.is_empty() {
            return Some(false);
        }
        total_states = total_states.checked_mul(domain.len())?;
        if total_states > MAX_FINITE_PRODUCT_STATES {
            return None;
        }
        arities.push(domain.len());
        domains.push((name, domain));
    }

    let mut values: BTreeMap<&str, ScalarValue> = BTreeMap::new();
    let mut types: BTreeMap<&str, TypeBinding> = BTreeMap::new();

    let verdict = tmpl_core::reachability::search_finite_product(
        &arities,
        MAX_FINITE_PRODUCT_STATES,
        |indices| {
            values.clear();
            types.clear();
            for (slot, (name, atoms)) in domains.iter().enumerate() {
                if let Some(&idx) = indices.get(slot)
                    && let Some(atom) = atoms.get(idx)
                {
                    match atom {
                        DomainAtom::Scalar(v) => {
                            values.insert(*name, *v);
                        }
                        DomainAtom::Type(tb) => {
                            types.insert(*name, tb.clone());
                        }
                    }
                }
            }
            let env = FiniteEnv {
                values: &values,
                types: &types,
                header,
            };
            let all_true = must_be_true.iter().all(|c| match c.holds(&env) {
                Ok(v) => v,
                Err(err) => {
                    tracing::trace!("wgsl-tmpl: finite reachability eval err: {err}");
                    false
                }
            });
            all_true
                && must_be_false.iter().all(|c| match c.holds(&env) {
                    Ok(v) => !v,
                    Err(err) => {
                        tracing::trace!("wgsl-tmpl: finite reachability eval err: {err}");
                        false
                    }
                })
        },
    );

    Some(matches!(
        verdict,
        tmpl_core::reachability::SatVerdict::Satisfiable
    ))
}

struct FiniteEnv<'a> {
    values: &'a BTreeMap<&'a str, ScalarValue>,
    types: &'a BTreeMap<&'a str, TypeBinding>,
    header: &'a Header,
}

impl Bindings for FiniteEnv<'_> {
    fn resolve(&self, name: &str) -> Resolution {
        let is_sym = self
            .header
            .value_constraint_of(name)
            .is_some_and(ValueConstraint::is_symbolic);
        Resolution::classify_with_override(
            if is_sym {
                None
            } else {
                self.values.get(name).copied()
            },
            is_sym || self.header.types.contains_key(name),
            self.header.overrides.contains_key(name),
        )
    }

    fn eval_match(&self, param: &str, variants: &[&str]) -> Result<bool, ErrorKind> {
        let subject = if let Some(tb) = self.types.get(param) {
            match tb {
                TypeBinding::Builtin(ty) => MatchSubject::BuiltinType(*ty),
                TypeBinding::Struct(st) => MatchSubject::StructType(st.as_str()),
            }
        } else if let Some(&v) = self.values.get(param) {
            MatchSubject::Value(v)
        } else {
            MatchSubject::Unbound
        };
        eval_match_against_header(self.header, param, variants, subject)
    }

    fn value_names(&self) -> impl Iterator<Item = &str> {
        self.header.params.keys().map(String::as_str)
    }
}
