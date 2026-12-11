//! Interprocedural W3C WGSL §14.7 uniformity and `var<workgroup>` shared-memory barrier auditor.

use std::collections::BTreeSet;

use naga::{
    AddressSpace, BuiltIn, Expression, Function, GlobalVariable, Handle, LocalVariable, Module,
    Statement,
};

pub(super) fn audit_uniformity_and_barriers(module: &Module) -> Result<(), String> {
    let wg_globals: BTreeSet<Handle<GlobalVariable>> = module
        .global_variables
        .iter()
        .filter_map(|(h, g)| (g.space == AddressSpace::WorkGroup).then_some(h))
        .collect();
    let priv_globals: BTreeSet<Handle<GlobalVariable>> = module
        .global_variables
        .iter()
        .filter_map(|(h, g)| (g.space == AddressSpace::Private).then_some(h))
        .collect();

    for ep in &module.entry_points {
        for check_subgroup_ops in [true, false] {
            let mut summary = FnAuditSummary::default();
            let mut visiting = BTreeSet::new();
            let empty_tainted = BTreeSet::new();
            let call_ctx = FnAuditCall {
                module,
                wg_globals: &wg_globals,
                priv_globals: &priv_globals,
                caller_non_uniform: false,
                caller_tainted_args: &empty_tainted,
                include_subgroup_varying: !check_subgroup_ops,
                check_subgroup_ops,
            };
            let _end_nu = audit_function(
                &call_ctx,
                &ep.function,
                &ep.name,
                &mut visiting,
                &mut summary,
            )?;
            if check_subgroup_ops
                && summary.wrote_workgroup
                && summary.read_workgroup
                && !summary.saw_workgroup_barrier
            {
                return Err(format!(
                    "entry point `{}` writes and reads workgroup shared memory without any `workgroupBarrier()`",
                    ep.name
                ));
            }
        }
    }
    Ok(())
}

#[derive(Default)]
struct FnAuditSummary {
    wrote_workgroup: bool,
    read_workgroup: bool,
    saw_workgroup_barrier: bool,
    returned_tainted: bool,
}

struct FnAuditCall<'a> {
    module: &'a Module,
    wg_globals: &'a BTreeSet<Handle<GlobalVariable>>,
    priv_globals: &'a BTreeSet<Handle<GlobalVariable>>,
    caller_non_uniform: bool,
    caller_tainted_args: &'a BTreeSet<u32>,
    include_subgroup_varying: bool,
    check_subgroup_ops: bool,
}

const fn is_varying_builtin(builtin: BuiltIn, include_subgroup_varying: bool) -> bool {
    matches!(
        builtin,
        BuiltIn::LocalInvocationId
            | BuiltIn::LocalInvocationIndex
            | BuiltIn::GlobalInvocationId
            | BuiltIn::SubgroupInvocationId
    ) || (include_subgroup_varying && matches!(builtin, BuiltIn::SubgroupId))
}

fn audit_function(
    call: &FnAuditCall<'_>,
    func: &Function,
    fn_label: &str,
    visiting: &mut BTreeSet<Handle<Function>>,
    summary: &mut FnAuditSummary,
) -> Result<bool, String> {
    let non_uniform_exprs = compute_function_taint(
        call.module,
        func,
        call.priv_globals,
        (call.caller_non_uniform, call.include_subgroup_varying),
        call.caller_tainted_args,
        visiting,
    );
    if block_returns_tainted(&func.body, call.caller_non_uniform, &non_uniform_exprs) {
        summary.returned_tainted = true;
    }

    let block_ctx = BlockAuditCtx {
        module: call.module,
        func,
        fn_label,
        wg_globals: call.wg_globals,
        priv_globals: call.priv_globals,
        tainted_exprs: &non_uniform_exprs,
        include_subgroup_varying: call.include_subgroup_varying,
        check_subgroup_ops: call.check_subgroup_ops,
    };
    audit_block(
        &block_ctx,
        &func.body,
        call.caller_non_uniform,
        visiting,
        summary,
    )
}

fn compute_function_taint(
    module: &Module,
    func: &Function,
    priv_globals: &BTreeSet<Handle<GlobalVariable>>,
    (caller_non_uniform, include_subgroup_varying): (bool, bool),
    caller_tainted_args: &BTreeSet<u32>,
    visiting: &mut BTreeSet<Handle<Function>>,
) -> BTreeSet<Handle<Expression>> {
    let mut non_uniform_args: BTreeSet<u32> = caller_tainted_args.clone();
    for (idx, arg) in func.arguments.iter().enumerate() {
        if let Some(naga::Binding::BuiltIn(b)) = arg.binding
            && is_varying_builtin(b, include_subgroup_varying)
        {
            match u32::try_from(idx) {
                Ok(arg_idx) => {
                    non_uniform_args.insert(arg_idx);
                }
                Err(err) => {
                    tracing::trace!(error = %err, idx, "function argument index overflow");
                }
            }
        }
    }

    let mut non_uniform_locals: BTreeSet<Handle<LocalVariable>> = BTreeSet::new();
    let mut non_uniform_privates: BTreeSet<Handle<GlobalVariable>> = BTreeSet::new();
    let mut non_uniform_call_results: BTreeSet<Handle<Expression>> = BTreeSet::new();
    let mut non_uniform_exprs: BTreeSet<Handle<Expression>> = BTreeSet::new();

    let max_iters = func
        .expressions
        .len()
        .saturating_add(func.local_variables.len())
        .saturating_add(4);
    for _ in 0..max_iters {
        let before = (
            non_uniform_exprs.len(),
            non_uniform_locals.len(),
            non_uniform_privates.len(),
            non_uniform_call_results.len(),
        );
        propagate_expr_taint(
            module,
            func,
            &ExprTaintSets {
                args: &non_uniform_args,
                locals: &non_uniform_locals,
                privates: &non_uniform_privates,
                call_results: &non_uniform_call_results,
            },
            include_subgroup_varying,
            &mut non_uniform_exprs,
        );
        let mut store_ctx = StoreTaintCtx {
            module,
            func,
            priv_globals,
            include_subgroup_varying,
            tainted_exprs: &non_uniform_exprs,
            tainted_locals: &mut non_uniform_locals,
            tainted_privates: &mut non_uniform_privates,
            tainted_call_results: &mut non_uniform_call_results,
            visiting,
        };
        let _end_nu = propagate_stmt_taint(&mut store_ctx, &func.body, caller_non_uniform);
        if (
            non_uniform_exprs.len(),
            non_uniform_locals.len(),
            non_uniform_privates.len(),
            non_uniform_call_results.len(),
        ) == before
        {
            break;
        }
    }
    non_uniform_exprs
}

struct ExprTaintSets<'a> {
    args: &'a BTreeSet<u32>,
    locals: &'a BTreeSet<Handle<LocalVariable>>,
    privates: &'a BTreeSet<Handle<GlobalVariable>>,
    call_results: &'a BTreeSet<Handle<Expression>>,
}

fn propagate_expr_taint(
    module: &Module,
    func: &Function,
    sets: &ExprTaintSets<'_>,
    include_subgroup_varying: bool,
    tainted: &mut BTreeSet<Handle<Expression>>,
) {
    for (h, expr) in func.expressions.iter() {
        if tainted.contains(&h) {
            continue;
        }
        if sets.call_results.contains(&h) {
            tainted.insert(h);
            continue;
        }
        let is_tainted = match expr {
            Expression::FunctionArgument(idx) => sets.args.contains(idx),
            Expression::LocalVariable(lv) => sets.locals.contains(lv),
            Expression::GlobalVariable(gv) => sets.privates.contains(gv),
            Expression::AtomicResult { .. } => true,
            Expression::SubgroupOperationResult { .. } => include_subgroup_varying,
            Expression::Access { base, index } => tainted.contains(base) || tainted.contains(index),
            Expression::AccessIndex { base, index } => {
                tainted.contains(base)
                    || expr_struct_member_is_non_uniform_builtin(
                        module,
                        func,
                        *base,
                        *index,
                        include_subgroup_varying,
                    )
            }
            Expression::Splat { value: base, .. }
            | Expression::Swizzle { vector: base, .. }
            | Expression::Load { pointer: base }
            | Expression::Unary { expr: base, .. }
            | Expression::As { expr: base, .. }
            | Expression::Derivative { expr: base, .. } => tainted.contains(base),
            Expression::Binary { left, right, .. } => {
                tainted.contains(left) || tainted.contains(right)
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                tainted.contains(condition) || tainted.contains(accept) || tainted.contains(reject)
            }
            Expression::Compose { components, .. } => {
                components.iter().any(|c| tainted.contains(c))
            }
            Expression::Math {
                arg,
                arg1,
                arg2,
                arg3,
                ..
            } => {
                tainted.contains(arg)
                    || arg1.is_some_and(|e| tainted.contains(&e))
                    || arg2.is_some_and(|e| tainted.contains(&e))
                    || arg3.is_some_and(|e| tainted.contains(&e))
            }
            _ => false,
        };
        if is_tainted {
            tainted.insert(h);
        }
    }
}

fn expr_struct_member_is_non_uniform_builtin(
    module: &Module,
    func: &Function,
    base: Handle<Expression>,
    member_idx: u32,
    include_subgroup_varying: bool,
) -> bool {
    let Expression::FunctionArgument(arg_idx) = func.expressions[base] else {
        return false;
    };
    let Some(arg) = func.arguments.get(arg_idx as usize) else {
        return false;
    };
    let naga::TypeInner::Struct { ref members, .. } = module.types[arg.ty].inner else {
        return false;
    };
    members
        .get(member_idx as usize)
        .and_then(|m| m.binding.as_ref())
        .is_some_and(|b| {
            matches!(b, naga::Binding::BuiltIn(bi) if is_varying_builtin(*bi, include_subgroup_varying))
        })
}

struct StoreTaintCtx<'a> {
    module: &'a Module,
    func: &'a Function,
    priv_globals: &'a BTreeSet<Handle<GlobalVariable>>,
    include_subgroup_varying: bool,
    tainted_exprs: &'a BTreeSet<Handle<Expression>>,
    tainted_locals: &'a mut BTreeSet<Handle<LocalVariable>>,
    tainted_privates: &'a mut BTreeSet<Handle<GlobalVariable>>,
    tainted_call_results: &'a mut BTreeSet<Handle<Expression>>,
    visiting: &'a mut BTreeSet<Handle<Function>>,
}

fn propagate_stmt_taint(ctx: &mut StoreTaintCtx<'_>, block: &[Statement], in_nu: bool) -> bool {
    let mut cur_nu = in_nu;
    for stmt in block {
        match stmt {
            Statement::Store { pointer, value } => {
                if cur_nu || ctx.tainted_exprs.contains(value) {
                    if let Some(lv) = root_local_var(ctx.func, *pointer) {
                        ctx.tainted_locals.insert(lv);
                    }
                    if let Some(gv) = root_global_var(ctx.func, *pointer)
                        && ctx.priv_globals.contains(&gv)
                    {
                        ctx.tainted_privates.insert(gv);
                    }
                }
            }
            Statement::Atomic {
                result: Some(res), ..
            } => {
                ctx.tainted_call_results.insert(*res);
            }
            Statement::Call {
                function,
                arguments,
                result: Some(res_expr),
            } => {
                let mut callee_args = BTreeSet::new();
                for (idx, arg_e) in arguments.iter().enumerate() {
                    if ctx.tainted_exprs.contains(arg_e)
                        && let Ok(u) = u32::try_from(idx)
                    {
                        callee_args.insert(u);
                    }
                }
                if cur_nu {
                    ctx.tainted_call_results.insert(*res_expr);
                } else if ctx.visiting.insert(*function) {
                    let callee = &ctx.module.functions[*function];
                    let callee_taint = compute_function_taint(
                        ctx.module,
                        callee,
                        ctx.priv_globals,
                        (false, ctx.include_subgroup_varying),
                        &callee_args,
                        ctx.visiting,
                    );
                    if block_returns_tainted(&callee.body, false, &callee_taint) {
                        ctx.tainted_call_results.insert(*res_expr);
                    }
                    ctx.visiting.remove(function);
                }
            }
            Statement::Block(b) => {
                cur_nu = propagate_stmt_taint(ctx, b, cur_nu);
            }
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                let br_nu = cur_nu || ctx.tainted_exprs.contains(condition);
                let _acc_end = propagate_stmt_taint(ctx, accept, br_nu);
                let _rej_end = propagate_stmt_taint(ctx, reject, br_nu);
                if block_has_non_uniform_exit(accept, br_nu, ctx.tainted_exprs)
                    || block_has_non_uniform_exit(reject, br_nu, ctx.tainted_exprs)
                {
                    cur_nu = true;
                }
            }
            Statement::Switch { selector, cases } => {
                let br_nu = cur_nu || ctx.tainted_exprs.contains(selector);
                for case in cases {
                    let _case_end = propagate_stmt_taint(ctx, &case.body, br_nu);
                    if (br_nu && block_returns_or_continues(&case.body))
                        || block_has_non_uniform_return(&case.body, br_nu, ctx.tainted_exprs)
                    {
                        cur_nu = true;
                    }
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                let break_tainted = break_if.is_some_and(|e| ctx.tainted_exprs.contains(&e));
                let loop_nu = cur_nu
                    || break_tainted
                    || block_has_non_uniform_loop_exit(body, cur_nu, ctx.tainted_exprs)
                    || block_has_non_uniform_loop_exit(continuing, cur_nu, ctx.tainted_exprs);
                let _b = propagate_stmt_taint(ctx, body, loop_nu);
                let _c = propagate_stmt_taint(ctx, continuing, loop_nu);
                if block_has_non_uniform_return(body, loop_nu, ctx.tainted_exprs)
                    || block_has_non_uniform_return(continuing, loop_nu, ctx.tainted_exprs)
                {
                    cur_nu = true;
                }
            }
            Statement::Return { .. } | Statement::Break | Statement::Continue if cur_nu => {
                return true;
            }
            _ => {}
        }
    }
    cur_nu
}

fn block_returns_tainted(
    block: &[Statement],
    in_nu: bool,
    tainted_exprs: &BTreeSet<Handle<Expression>>,
) -> bool {
    let mut cur_nu = in_nu;
    for stmt in block {
        match stmt {
            Statement::Return { value: Some(v) } if cur_nu || tainted_exprs.contains(v) => {
                return true;
            }
            Statement::Block(b) => {
                if block_returns_tainted(b, cur_nu, tainted_exprs) {
                    return true;
                }
                if block_has_non_uniform_exit(b, cur_nu, tainted_exprs) {
                    cur_nu = true;
                }
            }
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                let br_nu = cur_nu || tainted_exprs.contains(condition);
                if block_returns_tainted(accept, br_nu, tainted_exprs)
                    || block_returns_tainted(reject, br_nu, tainted_exprs)
                {
                    return true;
                }
                if block_has_non_uniform_exit(accept, br_nu, tainted_exprs)
                    || block_has_non_uniform_exit(reject, br_nu, tainted_exprs)
                {
                    cur_nu = true;
                }
            }
            Statement::Switch { selector, cases } => {
                let br_nu = cur_nu || tainted_exprs.contains(selector);
                for c in cases {
                    if block_returns_tainted(&c.body, br_nu, tainted_exprs) {
                        return true;
                    }
                    if (br_nu && block_returns_or_continues(&c.body))
                        || block_has_non_uniform_return(&c.body, br_nu, tainted_exprs)
                    {
                        cur_nu = true;
                    }
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                let loop_nu = cur_nu
                    || break_if.is_some_and(|e| tainted_exprs.contains(&e))
                    || block_has_non_uniform_loop_exit(body, cur_nu, tainted_exprs)
                    || block_has_non_uniform_loop_exit(continuing, cur_nu, tainted_exprs);
                if block_returns_tainted(body, loop_nu, tainted_exprs)
                    || block_returns_tainted(continuing, loop_nu, tainted_exprs)
                {
                    return true;
                }
                if block_has_non_uniform_return(body, loop_nu, tainted_exprs) {
                    cur_nu = true;
                }
            }
            _ => {}
        }
    }
    false
}

fn root_local_var(func: &Function, mut expr: Handle<Expression>) -> Option<Handle<LocalVariable>> {
    for _ in 0..8 {
        match func.expressions[expr] {
            Expression::LocalVariable(lv) => return Some(lv),
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                expr = base;
            }
            _ => return None,
        }
    }
    None
}

fn root_global_var(
    func: &Function,
    mut expr: Handle<Expression>,
) -> Option<Handle<GlobalVariable>> {
    for _ in 0..8 {
        match func.expressions[expr] {
            Expression::GlobalVariable(gv) => return Some(gv),
            Expression::Access { base, .. }
            | Expression::AccessIndex { base, .. }
            | Expression::Load { pointer: base } => {
                expr = base;
            }
            _ => return None,
        }
    }
    None
}

struct BlockAuditCtx<'a> {
    module: &'a Module,
    func: &'a Function,
    fn_label: &'a str,
    wg_globals: &'a BTreeSet<Handle<GlobalVariable>>,
    priv_globals: &'a BTreeSet<Handle<GlobalVariable>>,
    tainted_exprs: &'a BTreeSet<Handle<Expression>>,
    include_subgroup_varying: bool,
    check_subgroup_ops: bool,
}

fn audit_block(
    ctx: &BlockAuditCtx<'_>,
    block: &[Statement],
    in_non_uniform: bool,
    visiting: &mut BTreeSet<Handle<Function>>,
    summary: &mut FnAuditSummary,
) -> Result<bool, String> {
    let BlockAuditCtx {
        module,
        func,
        fn_label,
        wg_globals,
        priv_globals,
        tainted_exprs,
        include_subgroup_varying,
        check_subgroup_ops,
    } = *ctx;
    let mut current_non_uniform = in_non_uniform;
    for stmt in block {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    if let Expression::Load { pointer } = func.expressions[h]
                        && let Some(gv) = root_global_var(func, pointer)
                        && wg_globals.contains(&gv)
                    {
                        summary.read_workgroup = true;
                    }
                }
            }
            Statement::Store { pointer, .. } => {
                if let Some(gv) = root_global_var(func, *pointer)
                    && wg_globals.contains(&gv)
                {
                    summary.wrote_workgroup = true;
                }
            }
            Statement::ControlBarrier(barrier) | Statement::MemoryBarrier(barrier) => {
                let is_wg_or_storage = barrier.contains(naga::Barrier::WORK_GROUP)
                    || barrier.contains(naga::Barrier::STORAGE);
                if barrier.contains(naga::Barrier::WORK_GROUP) {
                    summary.saw_workgroup_barrier = true;
                }
                if current_non_uniform && (check_subgroup_ops || is_wg_or_storage) {
                    return Err(format!(
                        "non-uniform barrier `{barrier:?}` in `{fn_label}` violates W3C WGSL §14.7 uniformity"
                    ));
                }
            }
            Statement::SubgroupBallot { .. }
            | Statement::SubgroupCollectiveOperation { .. }
            | Statement::SubgroupGather { .. } => {
                if check_subgroup_ops && current_non_uniform {
                    return Err(format!(
                        "non-uniform subgroup collective/gather op in `{fn_label}` violates W3C WGSL §14.7 uniformity"
                    ));
                }
            }
            Statement::Block(b) => {
                current_non_uniform = audit_block(ctx, b, current_non_uniform, visiting, summary)?;
            }
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                let branch_nu = current_non_uniform || tainted_exprs.contains(condition);
                let _acc_end = audit_block(ctx, accept, branch_nu, visiting, summary)?;
                let _rej_end = audit_block(ctx, reject, branch_nu, visiting, summary)?;
                if block_has_non_uniform_exit(accept, branch_nu, tainted_exprs)
                    || block_has_non_uniform_exit(reject, branch_nu, tainted_exprs)
                {
                    current_non_uniform = true;
                }
            }
            Statement::Switch { selector, cases } => {
                let branch_nu = current_non_uniform || tainted_exprs.contains(selector);
                for case in cases {
                    let _c_end = audit_block(ctx, &case.body, branch_nu, visiting, summary)?;
                    if (branch_nu && block_returns_or_continues(&case.body))
                        || block_has_non_uniform_return(&case.body, branch_nu, tainted_exprs)
                    {
                        current_non_uniform = true;
                    }
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                let break_tainted = break_if.is_some_and(|e| tainted_exprs.contains(&e));
                let loop_iter_nu = current_non_uniform
                    || break_tainted
                    || block_has_non_uniform_loop_exit(body, current_non_uniform, tainted_exprs)
                    || block_has_non_uniform_loop_exit(
                        continuing,
                        current_non_uniform,
                        tainted_exprs,
                    );
                let _b_end = audit_block(ctx, body, loop_iter_nu, visiting, summary)?;
                let _c_end = audit_block(ctx, continuing, loop_iter_nu, visiting, summary)?;
                if block_has_non_uniform_return(body, loop_iter_nu, tainted_exprs)
                    || block_has_non_uniform_return(continuing, loop_iter_nu, tainted_exprs)
                {
                    current_non_uniform = true;
                }
            }
            Statement::Call {
                function,
                arguments,
                ..
            } if visiting.insert(*function) => {
                let callee = &module.functions[*function];
                let callee_name = callee.name.as_deref().unwrap_or("<helper>");
                let mut callee_tainted_args = BTreeSet::new();
                for (arg_idx, arg_expr) in arguments.iter().enumerate() {
                    if tainted_exprs.contains(arg_expr) {
                        match u32::try_from(arg_idx) {
                            Ok(idx_u32) => {
                                callee_tainted_args.insert(idx_u32);
                            }
                            Err(err) => {
                                tracing::trace!(
                                    error = %err,
                                    arg_idx,
                                    "callee argument index overflow"
                                );
                            }
                        }
                    }
                }
                let call_ctx = FnAuditCall {
                    module,
                    wg_globals,
                    priv_globals,
                    caller_non_uniform: current_non_uniform,
                    caller_tainted_args: &callee_tainted_args,
                    include_subgroup_varying,
                    check_subgroup_ops,
                };
                let _callee_nu = audit_function(
                    &call_ctx,
                    callee,
                    &format!("{fn_label}->{callee_name}"),
                    visiting,
                    summary,
                )?;
                visiting.remove(function);
            }
            _ => {}
        }
    }
    Ok(current_non_uniform)
}

fn block_has_non_uniform_exit(
    block: &[Statement],
    in_nu: bool,
    tainted_exprs: &BTreeSet<Handle<Expression>>,
) -> bool {
    let cur_nu = in_nu;
    for stmt in block {
        match stmt {
            Statement::Return { .. } | Statement::Break | Statement::Continue if cur_nu => {
                return true;
            }
            Statement::Block(b) if block_has_non_uniform_exit(b, cur_nu, tainted_exprs) => {
                return true;
            }
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                let br_nu = cur_nu || tainted_exprs.contains(condition);
                if block_has_non_uniform_exit(accept, br_nu, tainted_exprs)
                    || block_has_non_uniform_exit(reject, br_nu, tainted_exprs)
                {
                    return true;
                }
            }
            Statement::Switch { selector, cases } => {
                let br_nu = cur_nu || tainted_exprs.contains(selector);
                for c in cases {
                    if (br_nu && block_returns_or_continues(&c.body))
                        || block_has_non_uniform_return(&c.body, br_nu, tainted_exprs)
                    {
                        return true;
                    }
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                let loop_nu = cur_nu
                    || break_if.is_some_and(|e| tainted_exprs.contains(&e))
                    || block_has_non_uniform_loop_exit(body, cur_nu, tainted_exprs)
                    || block_has_non_uniform_loop_exit(continuing, cur_nu, tainted_exprs);
                if block_has_non_uniform_return(body, loop_nu, tainted_exprs)
                    || block_has_non_uniform_return(continuing, loop_nu, tainted_exprs)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn block_has_non_uniform_loop_exit(
    block: &[Statement],
    in_nu: bool,
    tainted_exprs: &BTreeSet<Handle<Expression>>,
) -> bool {
    block_has_non_uniform_exit(block, in_nu, tainted_exprs)
}

fn block_has_non_uniform_return(
    block: &[Statement],
    in_nu: bool,
    tainted_exprs: &BTreeSet<Handle<Expression>>,
) -> bool {
    let mut cur_nu = in_nu;
    for stmt in block {
        match stmt {
            Statement::Return { .. } if cur_nu => {
                return true;
            }
            Statement::Block(b) => {
                if block_has_non_uniform_return(b, cur_nu, tainted_exprs) {
                    return true;
                }
                if block_has_non_uniform_exit(b, cur_nu, tainted_exprs) {
                    cur_nu = true;
                }
            }
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                let br_nu = cur_nu || tainted_exprs.contains(condition);
                if block_has_non_uniform_return(accept, br_nu, tainted_exprs)
                    || block_has_non_uniform_return(reject, br_nu, tainted_exprs)
                {
                    return true;
                }
                if block_has_non_uniform_exit(accept, br_nu, tainted_exprs)
                    || block_has_non_uniform_exit(reject, br_nu, tainted_exprs)
                {
                    cur_nu = true;
                }
            }
            Statement::Switch { selector, cases } => {
                let br_nu = cur_nu || tainted_exprs.contains(selector);
                for c in cases {
                    if block_has_non_uniform_return(&c.body, br_nu, tainted_exprs) {
                        return true;
                    }
                    if br_nu && block_returns_or_continues(&c.body) {
                        cur_nu = true;
                    }
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                let loop_nu = cur_nu
                    || break_if.is_some_and(|e| tainted_exprs.contains(&e))
                    || block_has_non_uniform_loop_exit(body, cur_nu, tainted_exprs)
                    || block_has_non_uniform_loop_exit(continuing, cur_nu, tainted_exprs);
                if block_has_non_uniform_return(body, loop_nu, tainted_exprs)
                    || block_has_non_uniform_return(continuing, loop_nu, tainted_exprs)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn block_returns_or_continues(block: &[Statement]) -> bool {
    block.iter().any(|s| match s {
        Statement::Return { .. } | Statement::Continue => true,
        Statement::Block(inner) => block_returns_or_continues(inner),
        Statement::If { accept, reject, .. } => {
            block_returns_or_continues(accept) || block_returns_or_continues(reject)
        }
        Statement::Switch { cases, .. } => {
            cases.iter().any(|c| block_returns_or_continues(&c.body))
        }
        Statement::Loop {
            body, continuing, ..
        } => {
            block_returns_unconditionally_or_conditionally(body)
                || block_returns_unconditionally_or_conditionally(continuing)
        }
        _ => false,
    })
}

fn block_returns_unconditionally_or_conditionally(block: &[Statement]) -> bool {
    block.iter().any(|s| match s {
        Statement::Return { .. } => true,
        Statement::Block(inner) => block_returns_unconditionally_or_conditionally(inner),
        Statement::If { accept, reject, .. } => {
            block_returns_unconditionally_or_conditionally(accept)
                || block_returns_unconditionally_or_conditionally(reject)
        }
        Statement::Switch { cases, .. } => cases
            .iter()
            .any(|c| block_returns_unconditionally_or_conditionally(&c.body)),
        Statement::Loop {
            body, continuing, ..
        } => {
            block_returns_unconditionally_or_conditionally(body)
                || block_returns_unconditionally_or_conditionally(continuing)
        }
        _ => false,
    })
}
