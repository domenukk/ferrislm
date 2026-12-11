//! Unit-level IR compiler turning a template body into coalesced [`CompiledOp`] spans and trees.

use std::{borrow::Cow, collections::BTreeMap, sync::OnceLock};

use super::{
    CompiledOp, CompiledUnit, CondArm, MatchArm, UnitFlags,
    cond::{CompiledCond, CompiledMatch, compile_match},
};
use crate::{
    comment::CommentState,
    directive::Directive,
    error::{Error, ErrorKind, Result},
    header::{Header, Unreferenced, include_stem},
    param::{
        DOMAIN_STRUCT_PREFIX, ScalarType, ScalarValue, ValueConstraint, WgslType, WgslTypeSet,
        format_bare_scalar, format_full_domain, format_symbolic_domain, format_value_domain,
    },
    placeholder::{self, render_names},
    walk::Site,
    wesl::{WeslValidationMode, validate_wesl_body},
};

type PendingMatchArm = (
    CompiledMatch,
    Option<(usize, CompiledCond)>,
    Vec<CompiledOp>,
);

enum BuildFrame<'h> {
    If {
        arms: Vec<CondArm>,
        current_line: usize,
        current_cond: CompiledCond,
        current_ops: Vec<CompiledOp>,
        else_ops: Option<Vec<CompiledOp>>,
        entry_brace_depth: usize,
    },
    Match {
        param: String,
        kind: MatchDomainKind<'h>,
        arms: Vec<MatchArm>,
        current: Option<PendingMatchArm>,
        else_ops: Option<Vec<CompiledOp>>,
        entry_brace_depth: usize,
    },
    MatchInline {
        arm_matcher: CompiledMatch,
        arm_guard: Option<(usize, CompiledCond)>,
        arm_ops: Vec<CompiledOp>,
        else_ops: Option<Vec<CompiledOp>>,
        all_covered: bool,
        entry_brace_depth: usize,
    },
}

enum MatchDomainKind<'h> {
    Type {
        domain: &'h [WgslType],
        struct_domain: &'h [String],
        covered: WgslTypeSet,
        covered_structs: Vec<bool>,
    },
    Value {
        ty: ScalarType,
        domain: &'h [ScalarValue],
        covered: Vec<bool>,
    },
    Symbolic {
        domain: &'h [String],
        covered: Vec<bool>,
    },
}

fn active_ops_mut<'a>(
    root_ops: &'a mut Vec<CompiledOp>,
    stack: &'a mut [BuildFrame<'_>],
) -> Option<&'a mut Vec<CompiledOp>> {
    match stack.last_mut() {
        None => Some(root_ops),
        Some(BuildFrame::If {
            current_ops,
            else_ops,
            ..
        }) => Some(else_ops.as_mut().unwrap_or(current_ops)),
        Some(BuildFrame::Match {
            current, else_ops, ..
        }) => {
            if let Some(e) = else_ops.as_mut() {
                Some(e)
            } else {
                current.as_mut().map(|(_, _, ops)| ops)
            }
        }
        Some(BuildFrame::MatchInline {
            arm_ops, else_ops, ..
        }) => Some(else_ops.as_mut().unwrap_or(arm_ops)),
    }
}

/// Appends one validated source line to `target`, merging adjacent pure-LF lines into a single
/// zero-copy `StaticSpan { start, end }` and normalizing CRLF/EOF lines into merged `StaticOwned`.
fn push_static_line(source: &str, line: &str, target: &mut Vec<CompiledOp>) {
    let src_base = source.as_ptr() as usize;
    let line_start = (line.as_ptr() as usize).saturating_sub(src_base);
    let line_end = line_start.saturating_add(line.len());
    let has_direct_lf = source.as_bytes().get(line_end) == Some(&b'\n');
    if has_direct_lf {
        let span_end = line_end.saturating_add(1);
        if let Some(CompiledOp::StaticSpan { end, .. }) = target.last_mut()
            && *end == line_start
        {
            *end = span_end;
            return;
        }
        target.push(CompiledOp::StaticSpan {
            start: line_start,
            end: span_end,
        });
    } else {
        if let Some(CompiledOp::StaticOwned(prev)) = target.last_mut() {
            let mut grown =
                String::with_capacity(prev.len().saturating_add(line.len()).saturating_add(1));
            grown.push_str(prev);
            grown.push_str(line);
            grown.push('\n');
            *prev = grown.into_boxed_str();
            return;
        }
        let mut s = String::with_capacity(line.len().saturating_add(1));
        s.push_str(line);
        s.push('\n');
        target.push(CompiledOp::StaticOwned(s.into_boxed_str()));
    }
}

pub(super) fn compile_single_unit(
    unit: &str,
    source: Cow<'static, str>,
    header: Header,
    known_headers: &BTreeMap<String, Header>,
    wesl_mode: WeslValidationMode,
    prevalidated_wesl: bool,
) -> Result<CompiledUnit> {
    let mut root_ops: Vec<CompiledOp> = Vec::new();
    let mut static_bytes = 0_usize;
    let mut body_start_offset: Option<usize> = None;
    {
        let src: &str = source.as_ref();
        let mut unreferenced = Unreferenced::of(&header);
        let mut stack: Vec<BuildFrame<'_>> = Vec::new();
        let mut last_line = header.end_line;
        let mut comment_state = CommentState::new();
        let mut brace_depth = 0_usize;
        let mut stmt_accum = String::new();
        let mut stmt_line = 1_usize;

        for (index, line) in src.lines().enumerate().skip(header.end_line) {
            if body_start_offset.is_none() {
                body_start_offset =
                    Some((line.as_ptr() as usize).saturating_sub(src.as_ptr() as usize));
            }
            let at = Site {
                unit,
                line: index.wrapping_add(1),
            };
            last_line = at.line;
            let parsed_directive = if comment_state.in_block_comment() {
                None
            } else {
                Directive::parse(line)
            };
            let Some(parsed) = parsed_directive else {
                placeholder::reject(unit, at.line, line)?;
                let mut redecl_err: Option<Error> = None;
                comment_state.for_each_code_segment(line, |seg| {
                    let seg_trim = seg.trim_start();
                    if redecl_err.is_none()
                        && (seg_trim.starts_with("{%") || seg_trim.starts_with("> {%"))
                    {
                        redecl_err = Some(at.error(ErrorKind::UnknownDirective {
                            directive: seg.trim().to_owned(),
                        }));
                        return;
                    }
                    unreferenced.note_code_segment(seg);
                    for ch in seg.chars() {
                        if stmt_accum.trim().is_empty() && !ch.is_whitespace() {
                            stmt_line = at.line;
                        }
                        match ch {
                            '{' => {
                                if redecl_err.is_none()
                                    && let Err(e) =
                                        header.check_redeclaration(unit, stmt_line, &stmt_accum)
                                {
                                    redecl_err = Some(e);
                                }
                                stmt_accum.clear();
                                brace_depth = brace_depth.saturating_add(1);
                            }
                            '}' => {
                                if redecl_err.is_none()
                                    && let Err(e) =
                                        header.check_redeclaration(unit, stmt_line, &stmt_accum)
                                {
                                    redecl_err = Some(e);
                                }
                                stmt_accum.clear();
                                brace_depth = brace_depth.saturating_sub(1);
                            }
                            ';' => {
                                if redecl_err.is_none()
                                    && let Err(e) =
                                        header.check_redeclaration(unit, stmt_line, &stmt_accum)
                                {
                                    redecl_err = Some(e);
                                }
                                stmt_accum.clear();
                            }
                            _ => stmt_accum.push(ch),
                        }
                    }
                    stmt_accum.push(' ');
                });
                if let Some(err) = redecl_err {
                    return Err(err);
                }
                if let Some(target_ops) = active_ops_mut(&mut root_ops, &mut stack) {
                    push_static_line(src, line, target_ops);
                    static_bytes = static_bytes.saturating_add(line.len()).saturating_add(1);
                }
                continue;
            };
            if !stmt_accum.trim().is_empty() {
                header.check_redeclaration(unit, stmt_line, &stmt_accum)?;
                stmt_accum.clear();
            }
            let directive = parsed.map_err(|rej| at.error(rej.into_kind()))?;
            unreferenced.note_directive(&directive);
            if let Directive::Include { target, .. } = &directive
                && let Some(frag_hdr) = known_headers.get(include_stem(target))
            {
                unreferenced.note_include_requirements(&header, &frag_hdr.requires);
            }
            compile_directive(
                at,
                &header,
                directive,
                &mut root_ops,
                &mut stack,
                &mut brace_depth,
            )?;
        }

        if !stmt_accum.trim().is_empty() {
            header.check_redeclaration(unit, stmt_line, &stmt_accum)?;
        }
        if comment_state.in_block_comment() {
            return Err(Error::new(
                unit,
                last_line.max(1),
                ErrorKind::UnterminatedBlockComment,
            ));
        }
        match stack.last() {
            Some(BuildFrame::Match { .. } | BuildFrame::MatchInline { .. }) => {
                return Err(Error::new(unit, last_line, ErrorKind::UnterminatedMatch));
            }
            Some(BuildFrame::If { .. }) => {
                return Err(Error::new(
                    unit,
                    last_line,
                    ErrorKind::UnterminatedConditional { count: stack.len() },
                ));
            }
            None => {}
        }
        let wesl_checked = OnceLock::new();
        if prevalidated_wesl {
            if let Err(_dup) = wesl_checked.set(Ok(())) {
                tracing::trace!("wesl_checked already initialized");
            }
        } else if wesl_mode == WeslValidationMode::FullWgslOrWesl {
            validate_wesl_body(unit, src, &header, wesl_mode)?;
            if let Err(_dup) = wesl_checked.set(Ok(())) {
                tracing::trace!("wesl_checked already initialized");
            }
        }
        unreferenced.finish(unit, &header)?;

        let body_slice = body_start_offset
            .and_then(|off| src.get(off..))
            .unwrap_or("");
        let flags = UnitFlags::scan(body_slice);
        let (fast_preamble_split, preamble_is_canonical) = match root_ops.first() {
            Some(&CompiledOp::StaticSpan { start, end }) => {
                let span = src.get(start..end).unwrap_or("");
                let rel = crate::synth::first_declaration_offset(span);
                let split_at = start.saturating_add(rel);
                let tail_flags =
                    crate::synth::scan_unit_flags_conservative(src.get(split_at..).unwrap_or(""));
                let tail_has_preamble =
                    tail_flags.has_wesl_import || tail_flags.has_wgsl_directives;
                let split = (rel < span.len()).then_some(rel);
                let canonical = if !flags.has_wesl_import && !flags.has_wgsl_directives {
                    true
                } else if !tail_has_preamble {
                    let pre = src.get(start..split_at).unwrap_or("");
                    crate::wesl::is_canonical_wesl_preamble(pre)
                } else {
                    false
                };
                (split, canonical)
            }
            _ => (None, !flags.has_wesl_import && !flags.has_wgsl_directives),
        };
        Ok(CompiledUnit {
            source,
            header,
            ops: root_ops.into_boxed_slice(),
            flags,
            fast_preamble_split,
            preamble_is_canonical,
            wesl_checked,
            static_bytes,
        })
    }
}

fn compile_directive<'h>(
    at: Site<'_>,
    header: &'h Header,
    directive: Directive<'_>,
    root_ops: &mut Vec<CompiledOp>,
    stack: &mut Vec<BuildFrame<'h>>,
    brace_depth: &mut usize,
) -> Result<()> {
    match directive {
        Directive::If(cond) => {
            let compiled = CompiledCond::compile(&cond, header).map_err(|k| at.error(k))?;
            stack.push(BuildFrame::If {
                arms: Vec::new(),
                current_line: at.line,
                current_cond: compiled,
                current_ops: Vec::new(),
                else_ops: None,
                entry_brace_depth: *brace_depth,
            });
        }
        Directive::Elif(cond) => {
            let Some(BuildFrame::If {
                arms,
                current_line,
                current_cond,
                current_ops,
                else_ops,
                entry_brace_depth,
            }) = stack.last_mut()
            else {
                return Err(at.error(ErrorKind::DanglingElif));
            };
            if else_ops.is_some() {
                return Err(at.error(ErrorKind::ElifAfterElse));
            }
            *brace_depth = *entry_brace_depth;
            let next_cond = CompiledCond::compile(&cond, header).map_err(|k| at.error(k))?;
            let prev_ops = core::mem::take(current_ops);
            let prev_cond = core::mem::replace(current_cond, next_cond);
            let prev_line = core::mem::replace(current_line, at.line);
            arms.push(CondArm {
                line: prev_line,
                cond: prev_cond,
                ops: prev_ops,
            });
        }
        Directive::Else => match stack.last_mut() {
            None => return Err(at.error(ErrorKind::DanglingElse)),
            Some(BuildFrame::If {
                arms,
                current_line,
                current_cond,
                current_ops,
                else_ops,
                entry_brace_depth,
            }) => {
                if else_ops.is_some() {
                    return Err(at.error(ErrorKind::RepeatedElse));
                }
                *brace_depth = *entry_brace_depth;
                let prev_ops = core::mem::take(current_ops);
                let prev_cond =
                    core::mem::replace(current_cond, CompiledCond::Const(ScalarValue::Bool(false)));
                arms.push(CondArm {
                    line: *current_line,
                    cond: prev_cond,
                    ops: prev_ops,
                });
                *else_ops = Some(Vec::new());
            }
            Some(BuildFrame::Match {
                arms,
                current,
                else_ops,
                entry_brace_depth,
                ..
            }) => {
                if else_ops.is_some() {
                    return Err(at.error(ErrorKind::RepeatedElse));
                }
                *brace_depth = *entry_brace_depth;
                if let Some((matcher, guard, ops)) = current.take() {
                    arms.push(MatchArm {
                        matcher,
                        guard,
                        ops,
                    });
                }
                *else_ops = Some(Vec::new());
            }
            Some(BuildFrame::MatchInline {
                else_ops,
                all_covered,
                entry_brace_depth,
                ..
            }) => {
                if else_ops.is_some() {
                    return Err(at.error(ErrorKind::RepeatedElse));
                }
                if *all_covered {
                    return Err(at.error(ErrorKind::UnreachableBranch {
                        branch: "//!else".to_owned(),
                    }));
                }
                *brace_depth = *entry_brace_depth;
                *else_ops = Some(Vec::new());
            }
        },
        Directive::Endif => {
            let Some(BuildFrame::If {
                mut arms,
                current_line,
                current_cond,
                current_ops,
                else_ops,
                ..
            }) = stack.pop()
            else {
                return Err(at.error(ErrorKind::DanglingEndif));
            };
            let final_else = if let Some(e) = else_ops {
                e
            } else {
                arms.push(CondArm {
                    line: current_line,
                    cond: current_cond,
                    ops: current_ops,
                });
                Vec::new()
            };
            if let Some(target) = active_ops_mut(root_ops, stack) {
                target.push(CompiledOp::If {
                    arms: arms.into_boxed_slice(),
                    else_ops: final_else.into_boxed_slice(),
                });
            }
        }
        Directive::Match(_)
        | Directive::MatchInline { .. }
        | Directive::Case { .. }
        | Directive::EndMatch => {
            compile_match_directive(at, header, directive, root_ops, stack, brace_depth)?;
        }
        Directive::Include { target, bindings } => {
            if *brace_depth > 0 {
                return Err(at.error(ErrorKind::IncludeInsideBlock {
                    target: target.to_owned(),
                }));
            }
            let owned_bindings: Box<[(Box<str>, Box<str>)]> = bindings
                .iter()
                .map(|&(k, v)| (k.into(), v.into()))
                .collect();
            let op = CompiledOp::Include {
                line: at.line,
                target: target.into(),
                stem: include_stem(target).into(),
                bindings: owned_bindings,
            };
            if let Some(out_ops) = active_ops_mut(root_ops, stack) {
                out_ops.push(op);
            }
        }
        Directive::Assert { condition, message } => {
            let compiled = CompiledCond::compile(&condition, header).map_err(|k| at.error(k))?;
            validate_message_placeholders(at, header, message)?;
            let op = CompiledOp::Assert {
                line: at.line,
                cond: compiled,
                raw_cond: condition.to_string().into_boxed_str(),
                message: message.into(),
            };
            if let Some(out_ops) = active_ops_mut(root_ops, stack) {
                out_ops.push(op);
            }
        }
        Directive::Panic(message) => {
            validate_message_placeholders(at, header, message)?;
            let op = CompiledOp::Panic {
                line: at.line,
                message: message.into(),
            };
            if let Some(out_ops) = active_ops_mut(root_ops, stack) {
                out_ops.push(op);
            }
        }
    }
    Ok(())
}

fn compile_match_directive<'h>(
    at: Site<'_>,
    header: &'h Header,
    directive: Directive<'_>,
    root_ops: &mut Vec<CompiledOp>,
    stack: &mut Vec<BuildFrame<'h>>,
    brace_depth: &mut usize,
) -> Result<()> {
    match directive {
        Directive::Match(param) => {
            let kind = open_match_domain(at, header, param)?;
            stack.push(BuildFrame::Match {
                param: param.to_owned(),
                kind,
                arms: Vec::new(),
                current: None,
                else_ops: None,
                entry_brace_depth: *brace_depth,
            });
        }
        Directive::MatchInline {
            param,
            variants,
            guard,
        } => {
            let mut kind = open_match_domain(at, header, param)?;
            let compiled_guard = match guard {
                Some(ref c) => Some((
                    at.line,
                    CompiledCond::compile(c, header).map_err(|k| at.error(k))?,
                )),
                None => None,
            };
            record_case_coverage(at, param, &mut kind, &variants, compiled_guard.is_some())?;
            let all_covered = match &kind {
                MatchDomainKind::Type {
                    domain,
                    covered,
                    covered_structs,
                    ..
                } => covered.covers(domain) && covered_structs.iter().all(|&c| c),
                MatchDomainKind::Value { covered, .. }
                | MatchDomainKind::Symbolic { covered, .. } => covered.iter().all(|&c| c),
            };
            let matcher = compile_match(header, param, &variants).map_err(|k| at.error(k))?;
            stack.push(BuildFrame::MatchInline {
                arm_matcher: matcher,
                arm_guard: compiled_guard,
                arm_ops: Vec::new(),
                else_ops: None,
                all_covered,
                entry_brace_depth: *brace_depth,
            });
        }
        Directive::Case { variants, guard } => {
            let compiled_guard = match guard {
                Some(ref c) => Some((
                    at.line,
                    CompiledCond::compile(c, header).map_err(|k| at.error(k))?,
                )),
                None => None,
            };
            let Some(BuildFrame::Match {
                param,
                kind,
                arms,
                current,
                else_ops,
                entry_brace_depth,
            }) = stack.last_mut()
            else {
                return Err(at.error(ErrorKind::DanglingCase));
            };
            if else_ops.is_some() {
                return Err(at.error(ErrorKind::CaseAfterElse));
            }
            *brace_depth = *entry_brace_depth;
            record_case_coverage(at, param, kind, &variants, compiled_guard.is_some())?;
            let matcher = compile_match(header, param, &variants).map_err(|k| at.error(k))?;
            if let Some((prev_m, prev_g, prev_ops)) = current.take() {
                arms.push(MatchArm {
                    matcher: prev_m,
                    guard: prev_g,
                    ops: prev_ops,
                });
            }
            *current = Some((matcher, compiled_guard, Vec::new()));
        }
        Directive::EndMatch => match stack.pop() {
            Some(BuildFrame::Match {
                param,
                kind,
                mut arms,
                current,
                else_ops,
                ..
            }) => {
                if let Some((m, g, ops)) = current {
                    arms.push(MatchArm {
                        matcher: m,
                        guard: g,
                        ops,
                    });
                }
                if else_ops.is_none() {
                    verify_exhaustive(at, &param, &kind)?;
                }
                if let Some(target) = active_ops_mut(root_ops, stack) {
                    target.push(CompiledOp::Match {
                        arms: arms.into_boxed_slice(),
                        else_ops: else_ops.unwrap_or_else(Vec::new).into_boxed_slice(),
                    });
                }
            }
            Some(BuildFrame::MatchInline {
                arm_matcher,
                arm_guard,
                arm_ops,
                else_ops,
                ..
            }) => {
                let arm = MatchArm {
                    matcher: arm_matcher,
                    guard: arm_guard,
                    ops: arm_ops,
                };
                if let Some(target) = active_ops_mut(root_ops, stack) {
                    target.push(CompiledOp::Match {
                        arms: Box::new([arm]),
                        else_ops: else_ops.unwrap_or_else(Vec::new).into_boxed_slice(),
                    });
                }
            }
            _ => return Err(at.error(ErrorKind::DanglingEndMatch)),
        },
        _ => {}
    }
    Ok(())
}

fn validate_message_placeholders(at: Site<'_>, header: &Header, message: &str) -> Result<()> {
    let declared_map: BTreeMap<String, String> = header
        .declared_names()
        .into_iter()
        .filter(|n| !header.enums.contains_key(*n))
        .map(|n| (n.to_owned(), String::new()))
        .collect();
    let _checked = placeholder::interpolate(at.unit, at.line, message, &declared_map)?;
    Ok(())
}

fn open_match_domain<'h>(
    at: Site<'_>,
    header: &'h Header,
    param: &str,
) -> Result<MatchDomainKind<'h>> {
    if let Some(tp) = header.types.get(param) {
        return Ok(MatchDomainKind::Type {
            domain: &tp.variants,
            struct_domain: &tp.struct_variants,
            covered: WgslTypeSet::default(),
            covered_structs: vec![false; tp.struct_variants.len()],
        });
    }
    if let Some(c) = header.value_constraint_of(param) {
        match c {
            ValueConstraint::Enum(domain) => {
                let ty = header.params.get(param).map_or_else(
                    || header.consts.get(param).map_or(ScalarType::U32, |cv| cv.ty),
                    |p| p.ty,
                );
                return Ok(MatchDomainKind::Value {
                    ty,
                    domain,
                    covered: vec![false; domain.len()],
                });
            }
            ValueConstraint::Symbolic { variants, .. } => {
                return Ok(MatchDomainKind::Symbolic {
                    domain: variants,
                    covered: vec![false; variants.len()],
                });
            }
            ValueConstraint::Unconstrained | ValueConstraint::Range { .. } => {}
        }
    }
    Err(
        at.error(compile_match(header, param, &[]).err().unwrap_or_else(|| {
            ErrorKind::UndeclaredTypeParam {
                name: param.to_owned(),
                declared: String::new(),
            }
        })),
    )
}

fn record_case_coverage(
    at: Site<'_>,
    param: &str,
    kind: &mut MatchDomainKind<'_>,
    variants: &[&str],
    is_guarded: bool,
) -> Result<()> {
    match kind {
        MatchDomainKind::Type {
            domain,
            struct_domain,
            covered,
            covered_structs,
        } => {
            let mut arm_b = WgslTypeSet::default();
            let mut arm_s = vec![false; struct_domain.len()];
            for &variant in variants {
                let sc = variant
                    .strip_prefix(DOMAIN_STRUCT_PREFIX)
                    .filter(|r| r.starts_with(char::is_whitespace))
                    .map_or(variant, str::trim);
                if let Some(idx) = struct_domain.iter().position(|s| s == sc) {
                    if covered_structs.get(idx).copied().unwrap_or(false)
                        || arm_s.get(idx).copied().unwrap_or(false)
                    {
                        return Err(at.error(ErrorKind::DuplicateMatchVariant {
                            param: param.to_owned(),
                            variant: sc.to_owned(),
                        }));
                    }
                    if let Some(slot) = arm_s.get_mut(idx) {
                        *slot = true;
                    }
                    if !is_guarded && let Some(slot) = covered_structs.get_mut(idx) {
                        *slot = true;
                    }
                    continue;
                }
                let parsed = match variant.parse::<WgslType>() {
                    Ok(ty) if domain.contains(&ty) => ty,
                    _ => {
                        return Err(at.error(ErrorKind::UnknownMatchVariant {
                            param: param.to_owned(),
                            variant: variant.to_owned(),
                            expected: format_full_domain(domain, struct_domain),
                        }));
                    }
                };
                if covered.contains(parsed) || arm_b.contains(parsed) {
                    return Err(at.error(ErrorKind::DuplicateMatchVariant {
                        param: param.to_owned(),
                        variant: variant.to_owned(),
                    }));
                }
                arm_b.insert(parsed);
                if !is_guarded {
                    covered.insert(parsed);
                }
            }
        }
        MatchDomainKind::Value {
            ty,
            domain,
            covered,
        } => {
            let mut arm = vec![false; domain.len()];
            for &variant in variants {
                let parsed = ty.parse_value(variant).map_err(|_e| {
                    at.error(ErrorKind::UnknownMatchVariant {
                        param: param.to_owned(),
                        variant: variant.to_owned(),
                        expected: format_value_domain(domain),
                    })
                })?;
                let Some(idx) = domain.iter().position(|&v| v == parsed) else {
                    return Err(at.error(ErrorKind::UnknownMatchVariant {
                        param: param.to_owned(),
                        variant: variant.to_owned(),
                        expected: format_value_domain(domain),
                    }));
                };
                if covered.get(idx).copied().unwrap_or(false)
                    || arm.get(idx).copied().unwrap_or(false)
                {
                    return Err(at.error(ErrorKind::DuplicateMatchVariant {
                        param: param.to_owned(),
                        variant: variant.to_owned(),
                    }));
                }
                if let Some(slot) = arm.get_mut(idx) {
                    *slot = true;
                }
                if !is_guarded && let Some(slot) = covered.get_mut(idx) {
                    *slot = true;
                }
            }
        }
        MatchDomainKind::Symbolic { domain, covered } => {
            let mut arm = vec![false; domain.len()];
            for &variant in variants {
                let Some(idx) = domain.iter().position(|v| v == variant) else {
                    return Err(at.error(ErrorKind::UnknownMatchVariant {
                        param: param.to_owned(),
                        variant: variant.to_owned(),
                        expected: format_symbolic_domain(domain),
                    }));
                };
                if covered.get(idx).copied().unwrap_or(false)
                    || arm.get(idx).copied().unwrap_or(false)
                {
                    return Err(at.error(ErrorKind::DuplicateMatchVariant {
                        param: param.to_owned(),
                        variant: variant.to_owned(),
                    }));
                }
                if let Some(slot) = arm.get_mut(idx) {
                    *slot = true;
                }
                if !is_guarded && let Some(slot) = covered.get_mut(idx) {
                    *slot = true;
                }
            }
        }
    }
    Ok(())
}

fn verify_exhaustive(at: Site<'_>, param: &str, kind: &MatchDomainKind<'_>) -> Result<()> {
    match kind {
        MatchDomainKind::Type {
            domain,
            struct_domain,
            covered,
            covered_structs,
        } => {
            if covered.covers(domain) && covered_structs.iter().all(|&c| c) {
                return Ok(());
            }
            let mut missing: Vec<String> = covered
                .missing_from(domain)
                .map(|ty| ty.as_str().to_owned())
                .collect();
            for (st, &seen) in struct_domain.iter().zip(covered_structs.iter()) {
                if !seen {
                    missing.push(st.clone());
                }
            }
            Err(at.error(ErrorKind::NonExhaustiveMatch {
                param: param.to_owned(),
                missing: render_names(missing),
            }))
        }
        MatchDomainKind::Value {
            domain, covered, ..
        } => {
            if covered.iter().all(|&c| c) {
                return Ok(());
            }
            let missing: Vec<String> = domain
                .iter()
                .zip(covered.iter())
                .filter(|&(_, &seen)| !seen)
                .map(|(&v, _)| format_bare_scalar(v))
                .collect();
            Err(at.error(ErrorKind::NonExhaustiveMatch {
                param: param.to_owned(),
                missing: missing.join(", "),
            }))
        }
        MatchDomainKind::Symbolic { domain, covered } => {
            if covered.iter().all(|&c| c) {
                return Ok(());
            }
            let missing: Vec<&str> = domain
                .iter()
                .zip(covered.iter())
                .filter(|&(_, &seen)| !seen)
                .map(|(v, _)| v.as_str())
                .collect();
            Err(at.error(ErrorKind::NonExhaustiveMatch {
                param: param.to_owned(),
                missing: missing.join(", "),
            }))
        }
    }
}
