//! One-line `//!` directive parsing, shared by expansion and validation.
//!
//! Keeping the grammar in one place is what lets [`crate::validate_source`] reject a
//! malformed shader at build time using exactly the rules [`crate::Template`] will apply
//! later at runtime, rather than an approximation of them.
//!
//! Every directive has exactly one spelling. Where `md-tmpl` writes `{% if !flag %}`,
//! this language writes `//!if !FLAG`; there is no `ifnot`, no `elseif`, and no
//! alternate closing tag, because a synonym is a second thing to keep in sync for no
//! expressive gain. The condition grammar itself lives in [`crate::condition`].

use crate::{
    condition::{Condition, ConditionSyntaxError},
    error::ErrorKind,
    names::is_identifier,
    placeholder,
};

/// Opens a template directive. Chosen so a directive is also a valid WGSL comment.
const DIRECTIVE_PREFIX: &str = "//!";

/// Keyword of `//!if COND`.
const KEYWORD_IF: &str = "if";
/// Keyword of `//!elif COND`.
const KEYWORD_ELIF: &str = "elif";
/// Keyword of `//!else`.
const KEYWORD_ELSE: &str = "else";
/// Keyword of `//!endif`.
const KEYWORD_ENDIF: &str = "endif";
/// Keyword of `//!match TypeParam`.
const KEYWORD_MATCH: &str = "match";
/// Keyword of `//!case variant [| variant]`.
const KEYWORD_CASE: &str = "case";
/// Keyword of `//!endmatch`.
const KEYWORD_ENDMATCH: &str = "endmatch";
/// Keyword of `//!include "path" [with K = V, ...]`.
const KEYWORD_INCLUDE: &str = "include";
/// Keyword of `//!panic "message"`.
const KEYWORD_PANIC: &str = "panic";
/// Keyword of `//!assert <cond> : "message"`.
const KEYWORD_ASSERT: &str = "assert";

/// Separates the condition and diagnostic message in `//!assert <cond> : "msg"`.
const ASSERT_SEPARATOR: char = ':';

/// Keyword introducing explicit bindings after an `//!include` target.
const KEYWORD_WITH: &str = "with";

/// Separates bindings inside a `with` clause, and variants inside a `//!case`.
const BINDING_SEPARATOR: char = ',';

/// Separates a binding's parameter from its value.
const BINDING_ASSIGN: char = '=';

/// Separates alternative variants in `//!case f32 | f16`.
const CASE_SEPARATOR: char = '|';

/// Quoting around an include target and a panic message.
const QUOTE: char = '"';

/// The argument of a keyword that takes none, such as `//!endif`.
const NO_ARGUMENT: &str = "";

/// Why a `//!` line was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DirectiveError<'a> {
    /// Not one of the ten keywords, or not the shape that keyword takes.
    Unknown(&'a str),
    /// An `//!if` / `//!elif` whose condition is outside the grammar.
    Condition {
        /// The condition as written.
        condition: &'a str,
        /// What the parser objected to.
        reason: ConditionSyntaxError,
    },
}

impl DirectiveError<'_> {
    /// Converts the rejection into the error the caller reports.
    pub(crate) fn into_kind(self) -> ErrorKind {
        match self {
            Self::Unknown(directive) => ErrorKind::UnknownDirective {
                directive: directive.to_owned(),
            },
            Self::Condition { condition, reason } => ErrorKind::ConditionSyntax {
                condition: condition.to_owned(),
                reason,
            },
        }
    }
}

/// A `//!` directive recognised by the template engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Directive<'a> {
    /// `//!if COND` — open a conditional block.
    If(Condition<'a>),
    /// `//!elif COND` — alternate branch of the enclosing conditional.
    Elif(Condition<'a>),
    /// `//!else` — invert the enclosing conditional, or the catch-all arm of a `//!match`.
    Else,
    /// `//!endif` — close the enclosing conditional.
    Endif,
    /// `//!match Param` — exhaustive dispatch over a type or enum domain.
    Match(&'a str),
    /// `//!match Param case a [| b] [&& COND]` — single-arm inline match (`md-tmpl` parity),
    /// with optional `//!else`, closed by `//!endmatch`.
    MatchInline {
        /// Type parameter, symbolic enum, or closed-domain integer enum being matched.
        param: &'a str,
        /// One or more `|`-separated variants.
        variants: Vec<&'a str>,
        /// Optional boolean guard condition after `&&`.
        guard: Option<Condition<'a>>,
    },
    /// `//!case f32 [| f16] [&& COND]` — arm of the enclosing `//!match` with optional guard.
    Case {
        /// One or more `|`-separated variants.
        variants: Vec<&'a str>,
        /// Optional boolean guard condition (`md-tmpl` parity); guarded arms do not satisfy
        /// exhaustiveness on their own.
        guard: Option<Condition<'a>>,
    },
    /// `//!endmatch` — close the enclosing `//!match`.
    EndMatch,
    /// `//!include "name" [with K = V, ...]` — splice in a registered source.
    Include {
        /// Registry key, relative path, or bare stem of the source to splice in.
        target: &'a str,
        /// Explicit parameter bindings; the included source sees nothing else.
        bindings: Vec<(&'a str, &'a str)>,
    },
    /// `//!panic "message"` — fail expansion loudly, interpolating `{{NAME}}` from scope.
    Panic(&'a str),
    /// `//!assert <cond> : "message"` — assert cross-parameter invariant during validation/expansion.
    Assert {
        /// Invariant condition that must hold.
        condition: Condition<'a>,
        /// Diagnostic message (supporting `{{NAME}}` interpolation) when the assertion fails.
        message: &'a str,
    },
}

impl<'a> Directive<'a> {
    /// Parses one source line.
    ///
    /// Returns `None` for ordinary shader source, and `Some(Err(err))` for a line that
    /// opens with `//!` but names something unrecognised — a typo like `//!endfi` is a
    /// hard error rather than a comment, because silently ignoring it would drop the
    /// conditional it was meant to close.
    pub(crate) fn parse(line: &'a str) -> Option<Result<Self, DirectiveError<'a>>> {
        let directive = line.trim_start().strip_prefix(DIRECTIVE_PREFIX)?.trim();
        let (keyword, argument) = directive
            .split_once(char::is_whitespace)
            .map_or((directive, NO_ARGUMENT), |(keyword, argument)| {
                (keyword, argument.trim())
            });
        let unknown = || Some(Err(DirectiveError::Unknown(directive)));

        let parsed = match (keyword, argument) {
            (KEYWORD_IF | KEYWORD_ELIF, condition) => {
                let parsed = match Condition::parse(condition) {
                    Ok(parsed) => parsed,
                    Err(reason) => {
                        return Some(Err(DirectiveError::Condition { condition, reason }));
                    }
                };
                if keyword == KEYWORD_IF {
                    Self::If(parsed)
                } else {
                    Self::Elif(parsed)
                }
            }
            (KEYWORD_ELSE, NO_ARGUMENT) => Self::Else,
            (KEYWORD_ENDIF, NO_ARGUMENT) => Self::Endif,
            (KEYWORD_MATCH, param) if is_identifier(param) => Self::Match(param),
            (KEYWORD_MATCH, rest) if !rest.is_empty() => {
                return Some(parse_inline_match(directive, rest));
            }
            (KEYWORD_CASE, clause) if !clause.is_empty() => {
                let (variants, guard) = match parse_case_clause(directive, clause) {
                    Ok(pair) => pair,
                    Err(err) => return Some(Err(err)),
                };
                Self::Case { variants, guard }
            }
            (KEYWORD_ENDMATCH, NO_ARGUMENT) => Self::EndMatch,
            (KEYWORD_INCLUDE, args) if !args.is_empty() => {
                return Some(parse_include(directive, args));
            }
            (KEYWORD_PANIC, message) => {
                let Some(unquoted) = strip_quotes(message) else {
                    return unknown();
                };
                Self::Panic(unquoted)
            }
            (KEYWORD_ASSERT, args) if !args.is_empty() => {
                return Some(parse_assert(directive, args));
            }
            _ => return unknown(),
        };

        Some(Ok(parsed))
    }

    /// Visits every name the directive references.
    ///
    /// Used by the unused-declaration check: a parameter referenced only by an `//!if`
    /// condition or forwarded by `//!include ... with K = NAME` is genuinely used.
    pub(crate) fn for_each_reference(&self, visit: &mut impl FnMut(&'a str)) {
        match self {
            Self::If(condition) | Self::Elif(condition) => condition.for_each_param(visit),
            Self::Assert { condition, message } => {
                condition.for_each_param(visit);
                placeholder::for_each_name(message, visit);
            }
            Self::Match(name) => visit(name),
            Self::MatchInline {
                param,
                guard,
                variants: _,
            } => {
                visit(param);
                if let Some(cond) = guard {
                    cond.for_each_param(visit);
                }
            }
            Self::Case { guard, variants: _ } => {
                if let Some(cond) = guard {
                    cond.for_each_param(visit);
                }
            }
            Self::Include { bindings, .. } => bindings.iter().for_each(|&(_, value)| visit(value)),
            Self::Panic(message) => placeholder::for_each_name(message, visit),
            Self::Else | Self::Endif | Self::EndMatch => {}
        }
    }
}

/// Parses `<variants> [&& <guard>]` shared by `//!case` and inline `//!match X case ...`.
fn parse_case_clause<'a>(
    directive: &'a str,
    clause: &'a str,
) -> Result<(Vec<&'a str>, Option<Condition<'a>>), DirectiveError<'a>> {
    let (variants_raw, guard_raw) = match clause.split_once("&&") {
        Some((lhs, rhs)) => (lhs.trim(), Some(rhs.trim())),
        None => (clause.trim(), None),
    };
    if variants_raw.is_empty() {
        return Err(DirectiveError::Unknown(directive));
    }
    let parsed: Vec<&'a str> = variants_raw.split(CASE_SEPARATOR).map(str::trim).collect();
    if parsed.iter().any(|v| v.is_empty() || *v == "_")
        || !parsed.iter().all(|variant| {
            is_identifier(variant)
                || variant
                    .strip_prefix(crate::param::DOMAIN_STRUCT_PREFIX)
                    .is_some_and(|rest| {
                        rest.starts_with(char::is_whitespace) && is_identifier(rest.trim())
                    })
                || crate::param::WgslType::parse_opt(variant).is_some()
                || matches!(
                    crate::param::ScalarType::I32.parse_value(variant),
                    Ok(crate::param::ScalarValue::I32(_))
                )
                || matches!(
                    crate::param::ScalarType::U32.parse_value(variant),
                    Ok(crate::param::ScalarValue::U32(_))
                )
        })
    {
        return Err(DirectiveError::Unknown(directive));
    }
    let guard = match guard_raw {
        Some(cond_str) => match Condition::parse(cond_str) {
            Ok(cond) => Some(cond),
            Err(reason) => {
                return Err(DirectiveError::Condition {
                    condition: cond_str,
                    reason,
                });
            }
        },
        None => None,
    };
    Ok((parsed, guard))
}

/// Parses `<Param> case <variants> [&& <guard>]` for single-arm `//!match` (`md-tmpl` parity).
fn parse_inline_match<'a>(
    directive: &'a str,
    rest: &'a str,
) -> Result<Directive<'a>, DirectiveError<'a>> {
    let Some((param_raw, after_param)) = rest.split_once(char::is_whitespace) else {
        return Err(DirectiveError::Unknown(directive));
    };
    let param = param_raw.trim();
    if !is_identifier(param) {
        return Err(DirectiveError::Unknown(directive));
    }
    let after_param = after_param.trim_start();
    let Some(after_case) = after_param.strip_prefix(KEYWORD_CASE) else {
        return Err(DirectiveError::Unknown(directive));
    };
    if !after_case.starts_with(char::is_whitespace) {
        return Err(DirectiveError::Unknown(directive));
    }
    let (variants, guard) = parse_case_clause(directive, after_case.trim())?;
    Ok(Directive::MatchInline {
        param,
        variants,
        guard,
    })
}

/// Parses `<cond> : "message"` for `//!assert`.
fn parse_assert<'a>(
    directive: &'a str,
    args: &'a str,
) -> Result<Directive<'a>, DirectiveError<'a>> {
    let trimmed = args.trim();
    let Some(msg_start_quote) = trimmed.find(QUOTE) else {
        return Err(DirectiveError::Unknown(directive));
    };
    let head = trimmed.get(..msg_start_quote).unwrap_or("").trim_end();
    let Some(cond_str) = head.strip_suffix(ASSERT_SEPARATOR).map(str::trim) else {
        return Err(DirectiveError::Unknown(directive));
    };
    let raw_msg = trimmed.get(msg_start_quote..).unwrap_or("");
    let Some(message) = strip_quotes(raw_msg) else {
        return Err(DirectiveError::Unknown(directive));
    };
    let condition = match Condition::parse(cond_str) {
        Ok(cond) => cond,
        Err(reason) => {
            return Err(DirectiveError::Condition {
                condition: cond_str,
                reason,
            });
        }
    };
    Ok(Directive::Assert { condition, message })
}

/// Parses `"target" [with K = V, ...]`, accepting arbitrary ASCII whitespace around `with`.
fn parse_include<'a>(
    directive: &'a str,
    args: &'a str,
) -> Result<Directive<'a>, DirectiveError<'a>> {
    let trimmed = args.trim();
    let Some(after_open) = trimmed.strip_prefix(QUOTE) else {
        return Err(DirectiveError::Unknown(directive));
    };
    let Some((target, tail)) = after_open.split_once(QUOTE) else {
        return Err(DirectiveError::Unknown(directive));
    };
    if target.is_empty() {
        return Err(DirectiveError::Unknown(directive));
    }

    let mut bindings = Vec::new();
    let tail_trimmed = tail.trim_start_matches(|c: char| c.is_ascii_whitespace());
    if !tail_trimmed.is_empty() {
        // Require at least one ASCII whitespace character between the closing quote and `with`.
        if tail.len() == tail_trimmed.len() {
            return Err(DirectiveError::Unknown(directive));
        }
        let Some(after_with) = tail_trimmed.strip_prefix(KEYWORD_WITH) else {
            return Err(DirectiveError::Unknown(directive));
        };
        let clause = after_with.trim_start_matches(|c: char| c.is_ascii_whitespace());
        if clause.len() == after_with.len() || clause.is_empty() {
            return Err(DirectiveError::Unknown(directive));
        }
        for pair in clause.split(BINDING_SEPARATOR) {
            let Some((param, value)) = pair.split_once(BINDING_ASSIGN) else {
                return Err(DirectiveError::Unknown(directive));
            };
            let (param, value) = (param.trim(), value.trim());
            if !is_identifier(param) || value.is_empty() {
                return Err(DirectiveError::Unknown(directive));
            }
            bindings.push((param, value));
        }
    }

    Ok(Directive::Include { target, bindings })
}

/// Removes the mandatory surrounding double quotes, returning `None` if they are absent.
fn strip_quotes(raw: &str) -> Option<&str> {
    raw.strip_prefix(QUOTE)?.strip_suffix(QUOTE)
}

#[cfg(test)]
mod tests {
    use super::{Directive, DirectiveError};
    use crate::condition::{Comparison, Condition, ConditionSyntaxError};

    #[test]
    fn plain_source_is_not_a_directive() {
        assert!(Directive::parse("let x = 1;").is_none());
        assert!(Directive::parse("// a normal comment").is_none());
    }

    #[test]
    fn parses_conditionals_with_the_md_tmpl_grammar() {
        let fast = || Box::new(Condition::Param("FAST"));
        assert_eq!(
            Directive::parse("    //!if FAST"),
            Some(Ok(Directive::If(Condition::Param("FAST"))))
        );
        assert_eq!(
            Directive::parse("//!if !FAST"),
            Some(Ok(Directive::If(Condition::Not(fast()))))
        );
        assert_eq!(
            Directive::parse("//!elif !SLOW"),
            Some(Ok(Directive::Elif(Condition::Not(Box::new(
                Condition::Param("SLOW")
            )))))
        );
        assert_eq!(
            Directive::parse("//!elif FAST && WORKGROUP_SIZE >= 64"),
            Some(Ok(Directive::Elif(Condition::And(
                fast(),
                Box::new(Condition::Compare {
                    op: Comparison::Ge,
                    left: Box::new(Condition::Param("WORKGROUP_SIZE")),
                    right: Box::new(Condition::Literal("64")),
                }),
            ))))
        );
        assert_eq!(Directive::parse("//!else"), Some(Ok(Directive::Else)));
        assert_eq!(Directive::parse("//!endif"), Some(Ok(Directive::Endif)));
    }

    #[test]
    fn reports_a_malformed_condition_with_its_reason() {
        assert_eq!(
            Directive::parse("//!if"),
            Some(Err(DirectiveError::Condition {
                condition: "",
                reason: ConditionSyntaxError::Empty,
            }))
        );
        assert_eq!(
            Directive::parse("//!elif A < B < C"),
            Some(Err(DirectiveError::Condition {
                condition: "A < B < C",
                reason: ConditionSyntaxError::ChainedComparison,
            }))
        );
    }

    #[test]
    fn parses_match_include_and_panic() {
        assert_eq!(
            Directive::parse("//!match Scalar"),
            Some(Ok(Directive::Match("Scalar")))
        );
        assert_eq!(
            Directive::parse("//!case f32 | f16"),
            Some(Ok(Directive::Case {
                variants: vec!["f32", "f16"],
                guard: None,
            }))
        );
        assert_eq!(
            Directive::parse("//!case f16 && SUBGROUP"),
            Some(Ok(Directive::Case {
                variants: vec!["f16"],
                guard: Some(Condition::Param("SUBGROUP")),
            }))
        );
        assert_eq!(
            Directive::parse("//!match Mode case Soft | Hard && FAST"),
            Some(Ok(Directive::MatchInline {
                param: "Mode",
                variants: vec!["Soft", "Hard"],
                guard: Some(Condition::Param("FAST")),
            }))
        );
        assert_eq!(
            Directive::parse("//!endmatch"),
            Some(Ok(Directive::EndMatch))
        );
        assert_eq!(
            Directive::parse(
                "//!include \"./include/reduce.tmpl.wgsl\" with Scalar = Scalar, WORKGROUP_SIZE = 64"
            ),
            Some(Ok(Directive::Include {
                target: "./include/reduce.tmpl.wgsl",
                bindings: vec![("Scalar", "Scalar"), ("WORKGROUP_SIZE", "64")]
            }))
        );
        assert_eq!(
            Directive::parse("//!panic \"unsupported {{Scalar}}\""),
            Some(Ok(Directive::Panic("unsupported {{Scalar}}")))
        );
    }

    #[test]
    fn rejects_removed_synonyms_and_wrong_arity() {
        for line in [
            "//!ifnot FAST",
            "//!elseif FAST",
            "//!elifnot FAST",
            "//!elseifnot FAST",
            "//! /match",
            "//!repeat I in N",
            "//!endrepeat",
            "//!for I in N",
            "//!endfor",
            "//!define FLAG",
            "//!set N 64",
            "//!frobnicate",
            "//!endif FLAG",
            "//!else FLAG",
            "//!match",
            "//!match 3d",
            "//!include",
            "//!include common",
            "//!panic unquoted",
            "//!unused: BOUNDS_CHECK",
            "//!unused BOUNDS_CHECK",
            "//!case f32 |",
            "//!case | f32",
            "//!case f32 || f16",
            "//!case |",
            "//!include \"common\"with Scalar = f32",
            "//!include \"common\" with",
            "//!include \"common\" extra",
        ] {
            assert!(
                matches!(
                    Directive::parse(line),
                    Some(Err(DirectiveError::Unknown(text))) if !text.is_empty()
                ),
                "should have been rejected: {line:?}"
            );
        }
    }

    fn referenced_names(line: &str) -> Vec<&str> {
        let directive = Directive::parse(line)
            .expect("a directive")
            .expect("well formed");
        let mut names = Vec::new();
        directive.for_each_reference(&mut |name| names.push(name));
        names
    }

    #[test]
    fn reports_the_names_a_directive_references() {
        assert_eq!(referenced_names("//!if !WITH_MASK"), ["WITH_MASK"]);
        assert_eq!(
            referenced_names("//!elif SUBGROUP && WORKGROUP_SIZE > 32"),
            ["SUBGROUP", "WORKGROUP_SIZE"]
        );
        assert_eq!(referenced_names("//!match Scalar"), ["Scalar"]);
        assert_eq!(
            referenced_names("//!include \"common\" with Scalar = Scalar, WORKGROUP_SIZE = 64"),
            ["Scalar", "64"]
        );
        assert_eq!(
            referenced_names("//!panic \"bad {{WORKGROUP_SIZE}}\""),
            ["WORKGROUP_SIZE"]
        );
        assert_eq!(referenced_names("//!endif"), Vec::<&str>::new());
    }

    #[test]
    fn parses_include_with_tabs_and_multiple_spaces() {
        assert_eq!(
            Directive::parse("//!include \"common\"\twith\tScalar = f32, N = 64"),
            Some(Ok(Directive::Include {
                target: "common",
                bindings: vec![("Scalar", "f32"), ("N", "64")],
            }))
        );
        assert_eq!(
            Directive::parse("//!include \"common\"   with   Scalar = f16"),
            Some(Ok(Directive::Include {
                target: "common",
                bindings: vec![("Scalar", "f16")],
            }))
        );
    }
}
