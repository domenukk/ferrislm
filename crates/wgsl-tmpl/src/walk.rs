//! The body walk shared by expansion and validation.
//!
//! [`crate::Template`] and [`crate::validate_source`] both read a unit's body line by
//! line, parse each directive once, keep a stack of open `//!if` / `//!match` blocks, and
//! enforce the same structural rules: balance, arm ordering, `//!case` membership,
//! exhaustiveness (over both `types:` and closed-domain integer `enum(...)` value params),
//! branch reachability over finite domains, `//!assert` invariants, body redeclarations,
//! stray `{{…}}`, and unused declarations.

use crate::{
    comment::CommentState,
    condition::Condition,
    directive::Directive,
    error::{Error, ErrorKind, Result},
    header::{Header, Unreferenced},
    param::{
        ScalarType, ScalarValue, ValueConstraint, WgslType, WgslTypeSet, format_bare_scalar,
        format_value_domain,
    },
    placeholder::{self, render_names},
    wesl::{WeslValidationMode, validate_wesl_body},
};

/// Where in a unit a line was found, for attributing an error to it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Site<'a> {
    /// The unit being walked.
    pub(crate) unit: &'a str,
    /// One-based line number.
    pub(crate) line: usize,
}

impl Site<'_> {
    /// Attributes `kind` to this line.
    pub(crate) fn error(self, kind: ErrorKind) -> Error {
        Error::new(self.unit, self.line, kind)
    }
}

/// What a walk does at the points where expansion and validation differ.
pub(crate) trait Visitor<'u> {
    /// Decides whether an `//!if` / `//!elif` arm is taken, or rejects the condition.
    fn condition(&mut self, at: Site<'_>, condition: &Condition<'u>) -> Result<bool>;

    /// Optionally proves that a branch path (`must_true` all true, `must_false` all false)
    /// is reachable over finite declared domains; validation rejects provably dead branches.
    fn check_branch_reachability(
        &mut self,
        _at: Site<'_>,
        _must_true: &[&Condition<'u>],
        _must_false: &[&Condition<'u>],
        _branch_desc: &str,
    ) -> Result<()> {
        Ok(())
    }

    /// Type-checks an inactive/skipped arm's condition without failing on runtime zero divisors.
    fn check_condition(&mut self, at: Site<'_>, condition: &Condition<'u>) -> Result<()> {
        let _ignored = self.condition(at, condition)?;
        Ok(())
    }

    /// The built-in type a `//!match` type parameter is bound to, if bound to a built-in.
    fn bound_type(&self, param: &str) -> Option<WgslType>;

    /// The user-defined struct name a `//!match` type parameter is bound to, if bound to a struct.
    fn bound_struct_type(&self, _param: &str) -> Option<&str> {
        None
    }

    /// The scalar value a `//!match` closed-domain value parameter is bound to, if bound.
    fn bound_value(&self, param: &str) -> Option<ScalarValue>;

    /// An ordinary source line.
    fn source_line(&mut self, line: &'u str, emitting: bool);

    /// A `//!panic` directive.
    fn panic(&mut self, at: Site<'_>, message: &'u str, emitting: bool) -> Result<()>;

    /// A `//!assert <cond> : "msg"` directive.
    fn assert_invariant(
        &mut self,
        at: Site<'_>,
        condition: &Condition<'u>,
        message: &'u str,
        emitting: bool,
    ) -> Result<()>;

    /// An `//!include` directive.
    fn include(
        &mut self,
        at: Site<'_>,
        target: &'u str,
        bindings: &[(&'u str, &'u str)],
        emitting: bool,
    ) -> Result<()>;

    /// Returns the `requires:` items declared by an included fragment, if known, so caller
    /// declarations satisfied into that contract count as genuinely referenced.
    fn include_requires(&self, _target: &str) -> &[crate::header::IncludeRequirement] {
        &[]
    }
}

/// One open `//!if` or `//!match` block.
struct Frame<'u> {
    /// Which arm is taken, and whether any arm already was.
    branch: Branch,
    /// What the block dispatches on.
    block: Block<'u>,
    /// Prior guarded `//!case` predicates (`match P case V && guard`) in this `//!match` block.
    prior_guards: Vec<Condition<'u>>,
    /// Brace depth at the start of the conditional/match block.
    entry_brace_depth: usize,
}

/// What a [`Frame`] dispatches on.
enum Block<'u> {
    /// A conditional opened by `//!if`, recording sibling arm conditions for dead-branch detection.
    If {
        /// Conditions of prior arms (`//!if`, earlier `//!elif`s) that must be `false` to reach later arms.
        prior_conditions: Vec<Condition<'u>>,
        /// Condition currently active in this arm (`None` inside `//!else`).
        active_condition: Option<Condition<'u>>,
    },
    /// An exhaustive dispatch opened by `//!match` over a `types:` parameter.
    MatchType {
        /// The type parameter being matched.
        param: &'u str,
        /// The built-in type it is bound to, when bound to a built-in.
        bound: Option<WgslType>,
        /// The struct name it is bound to, when bound to a user-defined `struct` variant.
        bound_struct: Option<String>,
        /// The parameter's built-in domain.
        domain: &'u [WgslType],
        /// The parameter's user-defined `struct` domain.
        struct_domain: &'u [String],
        /// The built-in variants `//!case` arms have covered so far.
        covered: WgslTypeSet,
        /// Flags tracking which `struct_domain` variants `//!case` arms have covered.
        covered_structs: Vec<bool>,
    },
    /// An exhaustive dispatch opened by `//!match` over a closed-domain `params:` `enum(...)`.
    MatchValue {
        /// The value parameter being matched.
        param: &'u str,
        /// The bound scalar value, when expanding.
        bound: Option<ScalarValue>,
        /// Declared scalar type (`u32` or `i32`).
        ty: ScalarType,
        /// The parameter's full closed domain.
        domain: &'u [ScalarValue],
        /// Parallel coverage flags for each slot in `domain`.
        covered: Vec<bool>,
    },
    /// An exhaustive dispatch opened by `//!match` over a symbolic unit `enum(VariantA, VariantB)`.
    MatchSymbolic {
        /// The parameter or constant being matched.
        param: &'u str,
        /// The bound `ScalarValue::U32(idx)`, when expanding.
        bound: Option<ScalarValue>,
        /// Ordered `PascalCase` variant domain.
        domain: &'u [String],
        /// Parallel coverage flags for each slot in `domain`.
        covered: Vec<bool>,
    },
    /// A single-arm inline `//!match Param case a [| b] [&& guard]` (`md-tmpl` parity),
    /// accepting an optional `//!else` and closing on `//!endmatch`.
    MatchInline {
        /// `true` when an unguarded inline arm already covered every variant in `param`'s domain,
        /// making a trailing `//!else` dead code.
        all_covered: bool,
    },
}

/// Which arm of a block is taken, and whether any arm already has been.
struct Branch {
    active: bool,
    taken: bool,
    else_seen: bool,
}

impl Branch {
    const fn opening(condition: bool) -> Self {
        Self {
            active: condition,
            taken: condition,
            else_seen: false,
        }
    }

    const fn next_arm(&mut self, condition: bool) {
        let take = condition && !self.taken;
        self.active = take;
        self.taken = self.taken || take;
    }
}

/// Walks one unit's body, enforcing every structural rule and calling `visitor` at the leaves.
pub(crate) fn walk<'u>(
    unit: &str,
    source: &'u str,
    header: &'u Header,
    wesl_mode: WeslValidationMode,
    visitor: &mut impl Visitor<'u>,
) -> Result<()> {
    let mut unreferenced = Unreferenced::of(header);
    let mut stack: Vec<Frame<'u>> = Vec::new();
    let mut last_line = header.end_line;
    let mut comment_state = CommentState::new();
    let mut brace_depth = 0_usize;
    let mut stmt_accum = String::new();
    let mut stmt_line = 1_usize;

    for (index, line) in source.lines().enumerate().skip(header.end_line) {
        let at = Site {
            unit,
            line: index.wrapping_add(1),
        };
        last_line = at.line;
        let emitting = stack.iter().all(|frame| frame.branch.active);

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
                                && let Err(err) =
                                    header.check_redeclaration(unit, stmt_line, &stmt_accum)
                            {
                                redecl_err = Some(err);
                            }
                            stmt_accum.clear();
                            brace_depth = brace_depth.saturating_add(1);
                        }
                        '}' => {
                            if redecl_err.is_none()
                                && let Err(err) =
                                    header.check_redeclaration(unit, stmt_line, &stmt_accum)
                            {
                                redecl_err = Some(err);
                            }
                            stmt_accum.clear();
                            brace_depth = brace_depth.saturating_sub(1);
                        }
                        ';' => {
                            if redecl_err.is_none()
                                && let Err(err) =
                                    header.check_redeclaration(unit, stmt_line, &stmt_accum)
                            {
                                redecl_err = Some(err);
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
            visitor.source_line(line, emitting);
            continue;
        };
        if !stmt_accum.trim().is_empty() {
            header.check_redeclaration(unit, stmt_line, &stmt_accum)?;
            stmt_accum.clear();
        }
        let directive = parsed.map_err(|rejection| at.error(rejection.into_kind()))?;
        unreferenced.note_directive(&directive);
        if let Directive::Include { target, .. } = &directive {
            unreferenced.note_include_requirements(header, visitor.include_requires(target));
        }
        step_directive(at, header, directive, &mut stack, &mut brace_depth, visitor)?;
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

    match stack.last().map(|frame| &frame.block) {
        Some(
            Block::MatchType { .. }
            | Block::MatchValue { .. }
            | Block::MatchSymbolic { .. }
            | Block::MatchInline { .. },
        ) => Err(Error::new(unit, last_line, ErrorKind::UnterminatedMatch)),
        Some(Block::If { .. }) => Err(Error::new(
            unit,
            last_line,
            ErrorKind::UnterminatedConditional { count: stack.len() },
        )),
        None => {
            validate_wesl_body(unit, source, header, wesl_mode)?;
            unreferenced.finish(unit, header)
        }
    }
}

/// Collects active enclosing `//!if` path constraints from `enclosing` frames.
fn collect_enclosing_path<'a, 'u>(
    enclosing: &'a [Frame<'u>],
    must_true: &mut Vec<&'a Condition<'u>>,
    must_false: &mut Vec<&'a Condition<'u>>,
) {
    for frame in enclosing {
        if let Block::If {
            prior_conditions,
            active_condition,
        } = &frame.block
        {
            for prior in prior_conditions {
                must_false.push(prior);
            }
            if let Some(active) = active_condition {
                must_true.push(active);
            }
        }
    }
}

/// Applies one parsed directive to the block stack and visitor.
fn step_directive<'u>(
    at: Site<'_>,
    header: &'u Header,
    directive: Directive<'u>,
    stack: &mut Vec<Frame<'u>>,
    brace_depth: &mut usize,
    visitor: &mut impl Visitor<'u>,
) -> Result<()> {
    let emitting = stack.iter().all(|frame| frame.branch.active);
    match directive {
        Directive::If(condition) => {
            let held = if emitting {
                visitor.condition(at, &condition)?
            } else {
                visitor.check_condition(at, &condition)?;
                false
            };
            let mut must_true = Vec::new();
            let mut must_false = Vec::new();
            collect_enclosing_path(stack, &mut must_true, &mut must_false);
            must_true.push(&condition);
            let desc = format!("//!if {condition}");
            visitor.check_branch_reachability(at, &must_true, &must_false, &desc)?;
            stack.push(Frame {
                branch: Branch::opening(held),
                block: Block::If {
                    prior_conditions: Vec::new(),
                    active_condition: Some(condition),
                },
                prior_guards: Vec::new(),
                entry_brace_depth: *brace_depth,
            });
        }
        Directive::Elif(condition) => {
            let Some(last_idx) = stack.len().checked_sub(1) else {
                return Err(at.error(ErrorKind::DanglingElif));
            };
            if !matches!(
                stack.get(last_idx).map(|f| &f.block),
                Some(Block::If { .. })
            ) {
                return Err(at.error(ErrorKind::DanglingElif));
            }
            if stack.get(last_idx).is_some_and(|f| f.branch.else_seen) {
                return Err(at.error(ErrorKind::ElifAfterElse));
            }
            let outer_active = stack
                .get(..last_idx)
                .is_none_or(|enc| enc.iter().all(|f| f.branch.active));
            let already_taken = stack.get(last_idx).is_some_and(|f| f.branch.taken);
            if let Some(frame) = stack.get(last_idx) {
                *brace_depth = frame.entry_brace_depth;
            }
            let held = if outer_active && !already_taken {
                visitor.condition(at, &condition)?
            } else {
                visitor.check_condition(at, &condition)?;
                false
            };

            // Build path constraints: all enclosing frames + all prior sibling arms (including the
            // just-ended active arm) must be false, and this `elif` condition must be true.
            {
                let (enclosing, current_slice) = stack.split_at(last_idx);
                let mut must_true = Vec::new();
                let mut must_false = Vec::new();
                collect_enclosing_path(enclosing, &mut must_true, &mut must_false);
                if let Some(Frame {
                    block:
                        Block::If {
                            prior_conditions,
                            active_condition,
                        },
                    ..
                }) = current_slice.first()
                {
                    for prior in prior_conditions {
                        must_false.push(prior);
                    }
                    if let Some(prev_active) = active_condition {
                        must_false.push(prev_active);
                    }
                }
                must_true.push(&condition);
                let desc = format!("//!elif {condition}");
                visitor.check_branch_reachability(at, &must_true, &must_false, &desc)?;
            }

            if let Some(Frame {
                branch,
                block:
                    Block::If {
                        prior_conditions,
                        active_condition,
                    },
                ..
            }) = stack.get_mut(last_idx)
            {
                if let Some(prev) = active_condition.take() {
                    prior_conditions.push(prev);
                }
                *active_condition = Some(condition);
                branch.next_arm(held);
            }
        }
        Directive::Else => step_else(at, stack, brace_depth, visitor)?,
        Directive::Endif => {
            let Some(Frame {
                block: Block::If { .. },
                ..
            }) = stack.pop()
            else {
                return Err(at.error(ErrorKind::DanglingEndif));
            };
        }
        Directive::Match(param) => {
            stack.push(open_match(at, header, param, visitor, *brace_depth)?);
        }
        Directive::MatchInline {
            param,
            variants,
            guard,
        } => {
            step_match_inline(
                InlineMatchSpec {
                    at,
                    header,
                    param,
                    variants: &variants,
                    guard: guard.as_ref(),
                    brace_depth: *brace_depth,
                    emitting,
                },
                stack,
                visitor,
            )?;
        }
        Directive::Case { variants, guard } => {
            step_match_case(at, &variants, guard.as_ref(), stack, brace_depth, visitor)?;
        }
        Directive::EndMatch => close_match(at, stack)?,
        Directive::Panic(message) => visitor.panic(at, message, emitting)?,
        Directive::Assert { condition, message } => {
            visitor.assert_invariant(at, &condition, message, emitting)?;
        }
        Directive::Include { target, bindings } => {
            if *brace_depth > 0 {
                return Err(at.error(ErrorKind::IncludeInsideBlock {
                    target: target.to_owned(),
                }));
            }
            visitor.include(at, target, &bindings, emitting)?;
        }
    }
    Ok(())
}

fn step_else<'u>(
    at: Site<'_>,
    stack: &mut [Frame<'u>],
    brace_depth: &mut usize,
    visitor: &mut impl Visitor<'u>,
) -> Result<()> {
    let Some(last_idx) = stack.len().checked_sub(1) else {
        return Err(at.error(ErrorKind::DanglingElse));
    };
    if stack.get(last_idx).is_some_and(|f| f.branch.else_seen) {
        return Err(at.error(ErrorKind::RepeatedElse));
    }
    if let Some(frame) = stack.get(last_idx) {
        *brace_depth = frame.entry_brace_depth;
    }
    if matches!(
        stack.get(last_idx).map(|f| &f.block),
        Some(Block::If { .. })
    ) {
        let (enclosing, current_slice) = stack.split_at(last_idx);
        let mut must_true = Vec::new();
        let mut must_false = Vec::new();
        collect_enclosing_path(enclosing, &mut must_true, &mut must_false);
        if let Some(Frame {
            block:
                Block::If {
                    prior_conditions,
                    active_condition,
                },
            ..
        }) = current_slice.first()
        {
            for prior in prior_conditions {
                must_false.push(prior);
            }
            if let Some(prev_active) = active_condition {
                must_false.push(prev_active);
            }
        }
        visitor.check_branch_reachability(at, &must_true, &must_false, "//!else")?;
    }
    if matches!(
        stack.get(last_idx).map(|f| &f.block),
        Some(Block::MatchInline { all_covered: true })
    ) {
        return Err(at.error(ErrorKind::UnreachableBranch {
            branch: "//!else".to_owned(),
        }));
    }
    if let Some(frame) = stack.get_mut(last_idx) {
        if let Block::If {
            prior_conditions,
            active_condition,
        } = &mut frame.block
            && let Some(prev) = active_condition.take()
        {
            prior_conditions.push(prev);
        }
        frame.branch.else_seen = true;
        frame.branch.next_arm(true);
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct InlineMatchSpec<'a, 'u> {
    at: Site<'a>,
    header: &'u Header,
    param: &'u str,
    variants: &'a [&'u str],
    guard: Option<&'a Condition<'u>>,
    brace_depth: usize,
    emitting: bool,
}

fn step_match_inline<'u>(
    spec: InlineMatchSpec<'_, 'u>,
    stack: &mut Vec<Frame<'u>>,
    visitor: &mut impl Visitor<'u>,
) -> Result<()> {
    let InlineMatchSpec {
        at,
        header,
        param,
        variants,
        guard,
        brace_depth,
        emitting,
    } = spec;
    let mut single = [open_match(at, header, param, visitor, brace_depth)?];
    if let Some(cond) = guard {
        visitor.check_condition(at, cond)?;
    }
    apply_case(at, &mut single, variants, guard.is_some())?;
    if let Some(cond) = guard {
        if emitting && single[0].branch.active && !visitor.condition(at, cond)? {
            single[0].branch = Branch::opening(false);
        }
        let arm_cond = Condition::And(
            Box::new(Condition::Match {
                param,
                variants: variants.to_vec(),
            }),
            Box::new(cond.clone()),
        );
        let mut must_true = Vec::new();
        let mut must_false = Vec::new();
        collect_enclosing_path(stack, &mut must_true, &mut must_false);
        must_true.push(&arm_cond);
        let desc = format!("//!match {param} case {} && {cond}", variants.join(" | "));
        visitor.check_branch_reachability(at, &must_true, &must_false, &desc)?;
    }
    let [opened] = single;
    let all_covered = match_frame_all_covered(&opened.block);
    stack.push(Frame {
        branch: opened.branch,
        block: Block::MatchInline { all_covered },
        prior_guards: Vec::new(),
        entry_brace_depth: brace_depth,
    });
    Ok(())
}

fn step_match_case<'u>(
    at: Site<'_>,
    variants: &[&'u str],
    guard: Option<&Condition<'u>>,
    stack: &mut [Frame<'u>],
    brace_depth: &mut usize,
    visitor: &mut impl Visitor<'u>,
) -> Result<()> {
    if let Some(frame) = stack.last() {
        *brace_depth = frame.entry_brace_depth;
    }
    if let Some(cond) = guard {
        visitor.check_condition(at, cond)?;
    }
    let prev_taken = stack.last().is_some_and(|f| f.branch.taken);
    apply_case(at, stack, variants, guard.is_some())?;
    let Some(cond) = guard else {
        return Ok(());
    };
    let Some(last_idx) = stack.len().checked_sub(1) else {
        return Ok(());
    };
    let outer_active = stack
        .get(..last_idx)
        .is_none_or(|enc| enc.iter().all(|f| f.branch.active));
    let matched_now = !prev_taken && stack.get(last_idx).is_some_and(|f| f.branch.active);
    if outer_active
        && matched_now
        && !visitor.condition(at, cond)?
        && let Some(frame) = stack.get_mut(last_idx)
    {
        frame.branch.active = false;
        frame.branch.taken = prev_taken;
    }
    let maybe_arm = {
        let (enclosing, current_slice) = stack.split_at(last_idx);
        if let Some(cur) = current_slice.first()
            && let Some(param) = match_frame_param(&cur.block)
        {
            let arm_cond = Condition::And(
                Box::new(Condition::Match {
                    param,
                    variants: variants.to_vec(),
                }),
                Box::new(cond.clone()),
            );
            let mut must_true = Vec::new();
            let mut must_false = Vec::new();
            collect_enclosing_path(enclosing, &mut must_true, &mut must_false);
            for pg in &cur.prior_guards {
                must_false.push(pg);
            }
            must_true.push(&arm_cond);
            let desc = format!("//!case {} && {cond}", variants.join(" | "));
            visitor.check_branch_reachability(at, &must_true, &must_false, &desc)?;
            Some(arm_cond)
        } else {
            None
        }
    };
    if let Some(arm_cond) = maybe_arm
        && let Some(frame) = stack.get_mut(last_idx)
    {
        frame.prior_guards.push(arm_cond);
    }
    Ok(())
}

/// Opens a `//!match` over a `types:` parameter or a closed-domain `params:` `enum(...)`.
fn open_match<'u>(
    at: Site<'_>,
    header: &'u Header,
    param: &'u str,
    visitor: &impl Visitor<'u>,
    entry_brace_depth: usize,
) -> Result<Frame<'u>> {
    if let Some(declaration) = header.types.get(param) {
        return Ok(Frame {
            branch: Branch::opening(false),
            block: Block::MatchType {
                param,
                bound: visitor.bound_type(param),
                bound_struct: visitor.bound_struct_type(param).map(str::to_owned),
                domain: &declaration.variants,
                struct_domain: &declaration.struct_variants,
                covered: WgslTypeSet::default(),
                covered_structs: vec![false; declaration.struct_variants.len()],
            },
            prior_guards: Vec::new(),
            entry_brace_depth,
        });
    }
    if let Some(constraint) = header.value_constraint_of(param) {
        match constraint {
            ValueConstraint::Enum(domain) => {
                let ty = header.params.get(param).map_or_else(
                    || header.consts.get(param).map_or(ScalarType::U32, |c| c.ty),
                    |p| p.ty,
                );
                return Ok(Frame {
                    branch: Branch::opening(false),
                    block: Block::MatchValue {
                        param,
                        bound: visitor.bound_value(param),
                        ty,
                        domain,
                        covered: vec![false; domain.len()],
                    },
                    prior_guards: Vec::new(),
                    entry_brace_depth,
                });
            }
            ValueConstraint::Symbolic { variants, .. } => {
                return Ok(Frame {
                    branch: Branch::opening(false),
                    block: Block::MatchSymbolic {
                        param,
                        bound: visitor.bound_value(param),
                        domain: variants,
                        covered: vec![false; variants.len()],
                    },
                    prior_guards: Vec::new(),
                    entry_brace_depth,
                });
            }
            ValueConstraint::Unconstrained | ValueConstraint::Range { .. } => {}
        }
    }
    let is_matchable_constraint = |c: &ValueConstraint| {
        matches!(
            c,
            ValueConstraint::Enum(_) | ValueConstraint::Symbolic { .. }
        )
    };
    let matchable =
        header
            .types
            .keys()
            .map(String::as_str)
            .chain(
                header.consts.iter().filter_map(|(k, c)| {
                    is_matchable_constraint(&c.constraint).then_some(k.as_str())
                }),
            )
            .chain(
                header.params.iter().filter_map(|(k, v)| {
                    is_matchable_constraint(&v.constraint).then_some(k.as_str())
                }),
            );
    Err(at.error(ErrorKind::UndeclaredTypeParam {
        name: param.to_owned(),
        declared: render_names(matchable),
    }))
}

/// Selects a `//!case` arm and records the variants it covers.
///
/// When `guard_ok` is `Some(held)` (`//!case V && COND`), the arm is taken iff a listed variant
/// matches the bound value AND `held` is `true`, and its variants are NOT marked as exhaustively
/// covered (so a later unguarded `//!case V` or `//!else` is still required).
fn apply_case(
    at: Site<'_>,
    stack: &mut [Frame<'_>],
    variants: &[&str],
    is_guarded: bool,
) -> Result<()> {
    let Some(frame) = stack.last_mut() else {
        return Err(at.error(ErrorKind::DanglingCase));
    };
    if frame.branch.else_seen
        && matches!(
            frame.block,
            Block::MatchType { .. }
                | Block::MatchValue { .. }
                | Block::MatchSymbolic { .. }
                | Block::MatchInline { .. }
        )
    {
        return Err(at.error(ErrorKind::CaseAfterElse));
    }
    let guard_passes = true;

    match &mut frame.block {
        Block::MatchType {
            param,
            bound,
            bound_struct,
            domain,
            struct_domain,
            covered,
            covered_structs,
        } => {
            let mut matches_bound = false;
            let mut arm_covered = WgslTypeSet::default();
            let mut arm_structs = vec![false; struct_domain.len()];
            for &variant in variants {
                let struct_candidate = variant
                    .strip_prefix(crate::param::DOMAIN_STRUCT_PREFIX)
                    .filter(|rest| rest.starts_with(char::is_whitespace))
                    .map_or(variant, str::trim);
                if let Some(s_idx) = struct_domain.iter().position(|s| s == struct_candidate) {
                    if covered_structs.get(s_idx).copied().unwrap_or(false)
                        || arm_structs.get(s_idx).copied().unwrap_or(false)
                    {
                        return Err(at.error(ErrorKind::DuplicateMatchVariant {
                            param: (*param).to_owned(),
                            variant: struct_candidate.to_owned(),
                        }));
                    }
                    if let Some(slot) = arm_structs.get_mut(s_idx) {
                        *slot = true;
                    }
                    if !is_guarded && let Some(slot) = covered_structs.get_mut(s_idx) {
                        *slot = true;
                    }
                    matches_bound =
                        matches_bound || bound_struct.as_deref() == Some(struct_candidate);
                    continue;
                }
                let parsed = match variant.parse::<WgslType>() {
                    Ok(ty) if domain.contains(&ty) => ty,
                    _ => {
                        return Err(at.error(ErrorKind::UnknownMatchVariant {
                            param: (*param).to_owned(),
                            variant: variant.to_owned(),
                            expected: crate::param::format_full_domain(domain, struct_domain),
                        }));
                    }
                };
                if covered.contains(parsed) || arm_covered.contains(parsed) {
                    return Err(at.error(ErrorKind::DuplicateMatchVariant {
                        param: (*param).to_owned(),
                        variant: variant.to_owned(),
                    }));
                }
                arm_covered.insert(parsed);
                if !is_guarded {
                    covered.insert(parsed);
                }
                matches_bound = matches_bound || Some(parsed) == *bound;
            }
            frame.branch.next_arm(matches_bound && guard_passes);
            Ok(())
        }
        Block::MatchValue {
            param,
            bound,
            ty,
            domain,
            covered,
        } => {
            let mut matches_bound = false;
            let mut arm_covered = vec![false; domain.len()];
            for &variant in variants {
                let parsed = match ty.parse_value(variant) {
                    Ok(val) => val,
                    Err(_err) => {
                        return Err(at.error(ErrorKind::UnknownMatchVariant {
                            param: (*param).to_owned(),
                            variant: variant.to_owned(),
                            expected: format_value_domain(domain),
                        }));
                    }
                };
                let Some(idx) = domain.iter().position(|&v| v == parsed) else {
                    return Err(at.error(ErrorKind::UnknownMatchVariant {
                        param: (*param).to_owned(),
                        variant: variant.to_owned(),
                        expected: format_value_domain(domain),
                    }));
                };
                if covered.get(idx).copied().unwrap_or(false)
                    || arm_covered.get(idx).copied().unwrap_or(false)
                {
                    return Err(at.error(ErrorKind::DuplicateMatchVariant {
                        param: (*param).to_owned(),
                        variant: variant.to_owned(),
                    }));
                }
                if let Some(slot) = arm_covered.get_mut(idx) {
                    *slot = true;
                }
                if !is_guarded && let Some(slot) = covered.get_mut(idx) {
                    *slot = true;
                }
                matches_bound = matches_bound || Some(parsed) == *bound;
            }
            frame.branch.next_arm(matches_bound && guard_passes);
            Ok(())
        }
        Block::MatchSymbolic {
            param,
            bound,
            domain,
            covered,
        } => {
            let mut matches_bound = false;
            let mut arm_covered = vec![false; domain.len()];
            for &variant in variants {
                let Some(idx) = domain.iter().position(|v| v == variant) else {
                    return Err(at.error(ErrorKind::UnknownMatchVariant {
                        param: (*param).to_owned(),
                        variant: variant.to_owned(),
                        expected: crate::param::format_symbolic_domain(domain),
                    }));
                };
                if covered.get(idx).copied().unwrap_or(false)
                    || arm_covered.get(idx).copied().unwrap_or(false)
                {
                    return Err(at.error(ErrorKind::DuplicateMatchVariant {
                        param: (*param).to_owned(),
                        variant: variant.to_owned(),
                    }));
                }
                if let Some(slot) = arm_covered.get_mut(idx) {
                    *slot = true;
                }
                if !is_guarded && let Some(slot) = covered.get_mut(idx) {
                    *slot = true;
                }
                matches_bound = matches_bound
                    || crate::param::usize_to_u32_opt(idx)
                        .is_some_and(|d| Some(ScalarValue::U32(d)) == *bound);
            }
            frame.branch.next_arm(matches_bound && guard_passes);
            Ok(())
        }
        Block::If { .. } | Block::MatchInline { .. } => Err(at.error(ErrorKind::DanglingCase)),
    }
}

/// Returns the matched parameter name for a multi-arm `Block::Match*` frame.
const fn match_frame_param<'u>(block: &Block<'u>) -> Option<&'u str> {
    match block {
        Block::MatchType { param, .. }
        | Block::MatchValue { param, .. }
        | Block::MatchSymbolic { param, .. } => Some(*param),
        Block::If { .. } | Block::MatchInline { .. } => None,
    }
}

/// Returns `true` when every variant in a `Block::Match*` frame is unguardedly covered.
fn match_frame_all_covered(block: &Block<'_>) -> bool {
    match block {
        Block::MatchType {
            domain,
            covered,
            covered_structs,
            ..
        } => covered.covers(domain) && covered_structs.iter().all(|&c| c),
        Block::MatchValue { covered, .. } | Block::MatchSymbolic { covered, .. } => {
            covered.iter().all(|&c| c)
        }
        Block::MatchInline { all_covered } => *all_covered,
        Block::If { .. } => false,
    }
}

/// Closes a `//!match`, requiring every declared variant to be covered unless an
/// `//!else` arm waived it.
fn close_match(at: Site<'_>, stack: &mut Vec<Frame<'_>>) -> Result<()> {
    let Some(frame) = stack.pop() else {
        return Err(at.error(ErrorKind::DanglingEndMatch));
    };
    match frame.block {
        Block::MatchType {
            param,
            domain,
            struct_domain,
            covered,
            covered_structs,
            ..
        } => {
            let all_structs_covered = covered_structs.iter().all(|&c| c);
            if frame.branch.else_seen || (covered.covers(domain) && all_structs_covered) {
                return Ok(());
            }
            let mut missing_items: Vec<String> = covered
                .missing_from(domain)
                .map(|ty| ty.as_str().to_owned())
                .collect();
            for (st, &seen) in struct_domain.iter().zip(covered_structs.iter()) {
                if !seen {
                    missing_items.push(st.clone());
                }
            }
            Err(at.error(ErrorKind::NonExhaustiveMatch {
                param: param.to_owned(),
                missing: render_names(missing_items),
            }))
        }
        Block::MatchValue {
            param,
            domain,
            covered,
            ..
        } => {
            if frame.branch.else_seen || covered.iter().all(|&c| c) {
                return Ok(());
            }
            let missing: Vec<String> = domain
                .iter()
                .zip(covered.iter())
                .filter(|&(_val, &seen)| !seen)
                .map(|(&val, _seen)| format_bare_scalar(val))
                .collect();
            Err(at.error(ErrorKind::NonExhaustiveMatch {
                param: param.to_owned(),
                missing: missing.join(", "),
            }))
        }
        Block::MatchSymbolic {
            param,
            domain,
            covered,
            ..
        } => {
            if frame.branch.else_seen || covered.iter().all(|&c| c) {
                return Ok(());
            }
            let missing: Vec<&str> = domain
                .iter()
                .zip(covered.iter())
                .filter(|&(_val, &seen)| !seen)
                .map(|(val, _seen)| val.as_str())
                .collect();
            Err(at.error(ErrorKind::NonExhaustiveMatch {
                param: param.to_owned(),
                missing: missing.join(", "),
            }))
        }
        Block::MatchInline { .. } => Ok(()),
        Block::If { .. } => Err(at.error(ErrorKind::DanglingEndMatch)),
    }
}
