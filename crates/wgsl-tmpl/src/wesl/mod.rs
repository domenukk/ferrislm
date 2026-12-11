//! WESL (WebGPU Extended Shading Language) static validation, import-tree parsing,
//! and `@if` / `@elif` / `@else` conditional-translation checks.

mod canonicalize;
mod eval;
mod keywords;
mod lexer;
mod resolver;

pub(crate) use canonicalize::{
    canonicalize_wesl_module, canonicalize_wesl_module_owned, find_wesl_import_line,
    hoist_wgsl_directives_if_needed, is_canonical_wesl_preamble, split_wesl_module_items,
};
pub(crate) use eval::parse_wesl_feature_flags;
use eval::{CondAttrKind, validate_attribute_at};
pub(crate) use keywords::is_forbidden_feature_ident;
#[cfg(test)]
use keywords::{FORBIDDEN_FEATURE_KEYWORDS, FORBIDDEN_PATH_IDENTS, WGSL_RESERVED_WORDS};
use lexer::{StreamEvent, Token, TokenKind, lex_body_tokens, lex_segment_tokens};
pub(crate) use lexer::{
    find_balanced_paren_end, has_wesl_condcomp_attr, strip_keyword_boundary,
    strip_leading_attrs_and_visibility,
};
pub(crate) use resolver::parse_wesl_import_paths;
use resolver::{consume_and_validate_import, format_import_snippet, reject_imports_in_non_wgsl};

use crate::{
    error::{Error, ErrorKind, Result},
    header::Header,
};

/// WESL `import` keyword.
pub(crate) const KW_IMPORT: &str = "import";
/// WESL `public` item visibility keyword.
pub(crate) const KW_PUBLIC: &str = "public";
/// WESL `private` item visibility keyword.
pub(crate) const KW_PRIVATE: &str = "private";
/// WGSL `enable` directive keyword.
pub(crate) const KW_ENABLE: &str = "enable";
/// WGSL `requires` directive keyword.
pub(crate) const KW_REQUIRES: &str = "requires";
/// WGSL `diagnostic` directive keyword.
pub(crate) const KW_DIAGNOSTIC: &str = "diagnostic";
/// WGSL `const_assert` keyword.
const KW_CONST_ASSERT: &str = "const_assert";
/// WGSL `struct` keyword.
const KW_STRUCT: &str = "struct";
/// WGSL `fn` keyword.
const KW_FN: &str = "fn";
/// WGSL `if` statement keyword.
const KW_IF_STMT: &str = "if";
/// WGSL `else` statement keyword.
const KW_ELSE_STMT: &str = "else";
/// WESL `@if` conditional attribute name.
const ATTR_IF: &str = "if";
/// WESL `@elif` conditional attribute name.
const ATTR_ELIF: &str = "elif";
/// WESL `@else` conditional attribute name.
const ATTR_ELSE: &str = "else";

/// Controls how [`validate_wesl_body`] validates WESL constructs for a shader unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WeslValidationMode {
    /// Full WESL `import` + `@if`/`@elif`/`@else` validation (`.tmpl.wesl` and `.tmpl.wgsl`).
    FullWgslOrWesl,
    /// Non-WGSL shader (`.tmpl.metal`, `.tmpl.glsl`): reject WESL `import` statements.
    RejectImportsInNonWgsl,
    /// Skip WESL checks (runtime expansion targeting `Msl` or `Glsl`).
    Disabled,
}

/// Top-level `TranslationUnit` section of a module-scope item in WESL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TopLevelSection {
    /// `[ @attr ]* [ public | private ]? import ...;`
    Import,
    /// `[ @attr ]* ( enable | requires | diagnostic ) ...;`
    Directive,
    /// Any other module-scope declaration (`alias`, `const`, `override`, `struct`, `var`, `fn`, compound `{ ... }`).
    Declaration,
}

/// Sibling item conditional-chain state within the current lexical scope (top-level, `{ ... }`, or `( ... )`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScopeChainState {
    /// Start of lexical scope: no preceding sibling item exists yet.
    StartOfScope,
    /// An `//!include` directive intervened at module scope, breaking any `@if`..`@else` chain.
    BrokenByInclude,
    /// A `//!if` or `//!match` template block intervened without every arm ending in a compatible `@if`/`@elif`.
    BrokenByTemplateBranch,
    /// Known immediately preceding sibling item in this scope.
    Known {
        section: TopLevelSection,
        cond: Option<CondAttrKind>,
    },
}

/// Grammatical kind of an open lexical scope (`Module`, `{ ... }`, or `( ... )`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScopeKind {
    /// Top-level `TranslationUnit`.
    Module,
    /// Module-scope `@if(...) { ... }` `CompoundGlobalDecl` (allows `GlobalDeclarationNode*`, forbids `import` and directives).
    CompoundGlobal,
    /// Comma-delimited declaration list (`struct { ... }` members or `fn(...)` parameters).
    CommaItems,
    /// Ordinary expression or `for(...)` header parentheses (never allows `@if`/`@elif`/`@else` inside).
    ExprParens,
    /// Statement/switch block `{ ... }` (`is_wgsl_if_body` marks `if` / `else if` bodies so trailing `else` continues the statement).
    Statements { is_wgsl_if_body: bool },
}

/// Pending header context deciding what the next `{` or `(` opens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PendingConstruct {
    None,
    Struct,
    FnBeforeParams,
    FnAfterParams,
    WgslIf,
}

/// Per-scope validation state pushed on `{` / `(` and popped on `}` / `)`.
#[derive(Debug, Clone, Copy)]
struct LexicalScope {
    kind: ScopeKind,
    chain: ScopeChainState,
    at_item_head: bool,
    angle_depth: usize,
    pending_construct: PendingConstruct,
    after_wgsl_if_close: bool,
}

/// Saved state at the entry of an open `//!if` or `//!match` template block.
#[derive(Debug, Clone)]
struct TemplateBlockFrame {
    entry_scopes: Vec<LexicalScope>,
    entry_brace_depth: usize,
    entry_paren_depth: usize,
    in_match_preamble: bool,
    has_else_or_cases: bool,
    all_arms_can_continue_cond_chain: bool,
    agreed_section: Option<TopLevelSection>,
}

/// Validates WESL `import` statements and `@if` / `@elif` / `@else` attributes across all
/// branches of `source`.
pub(crate) fn validate_wesl_body(
    unit: &str,
    source: &str,
    header: &Header,
    mode: WeslValidationMode,
) -> Result<()> {
    if mode == WeslValidationMode::Disabled {
        return Ok(());
    }

    let tokens = lex_body_tokens(source, header.end_line);
    if mode == WeslValidationMode::RejectImportsInNonWgsl {
        return reject_imports_in_non_wgsl(unit, &tokens);
    }

    validate_token_stream(unit, &tokens, header)
}

fn ensure_no_dangling_modifiers(
    unit: &str,
    pending_cond: Option<(CondAttrKind, usize)>,
    pending_vis: Option<(&str, usize)>,
    context: &str,
) -> Result<()> {
    if let Some((dangling, line)) = pending_cond {
        return Err(Error::new(
            unit,
            line,
            ErrorKind::InvalidWeslCondAttr {
                attr: dangling.attr_spelling().to_owned(),
                reason: format!(
                    "dangling `{}` attribute before {context} with no target item",
                    dangling.attr_spelling()
                ),
            },
        ));
    }
    if let Some((vis, line)) = pending_vis {
        return Err(Error::new(
            unit,
            line,
            ErrorKind::InvalidWeslImport {
                message: format!("dangling `{vis}` visibility modifier before {context}"),
            },
        ));
    }
    Ok(())
}

const fn arm_continuable_section(scopes: &[LexicalScope]) -> Option<TopLevelSection> {
    match scopes.last() {
        Some(LexicalScope {
            chain:
                ScopeChainState::Known {
                    section,
                    cond: Some(CondAttrKind::If | CondAttrKind::Elif),
                },
            ..
        }) => Some(*section),
        _ => None,
    }
}

struct TokenStreamState {
    scopes: Vec<LexicalScope>,
    frames: Vec<TemplateBlockFrame>,
    brace_depth: usize,
    paren_depth: usize,
    pending_cond_attr: Option<(CondAttrKind, usize)>,
    pending_visibility: Option<(&'static str, usize)>,
}

impl TokenStreamState {
    fn new() -> Self {
        Self {
            scopes: vec![LexicalScope {
                kind: ScopeKind::Module,
                chain: ScopeChainState::StartOfScope,
                at_item_head: true,
                angle_depth: 0,
                pending_construct: PendingConstruct::None,
                after_wgsl_if_close: false,
            }],
            frames: Vec::new(),
            brace_depth: 0,
            paren_depth: 0,
            pending_cond_attr: None,
            pending_visibility: None,
        }
    }
}

/// Validates all WESL `import` statements, `public`/`private` modifiers, and `@if` / `@elif` /
/// `@else` attributes across `events`.
fn validate_token_stream(unit: &str, events: &[StreamEvent<'_>], header: &Header) -> Result<()> {
    let mut st = TokenStreamState::new();
    let mut idx = 0_usize;

    while let Some(ev) = events.get(idx) {
        match *ev {
            StreamEvent::DirectiveNonEmitting => {
                idx = idx.saturating_add(1);
            }
            StreamEvent::DirectiveInclude { line } => {
                ensure_no_dangling_modifiers(
                    unit,
                    st.pending_cond_attr,
                    st.pending_visibility,
                    &format!("`//!include` on line {line}"),
                )?;
                if let Some(cur) = st.scopes.last_mut() {
                    cur.chain = ScopeChainState::BrokenByInclude;
                    cur.at_item_head = true;
                }
                idx = idx.saturating_add(1);
            }
            StreamEvent::DirectiveOpen { is_match, line } => {
                ensure_no_dangling_modifiers(
                    unit,
                    st.pending_cond_attr,
                    st.pending_visibility,
                    &format!("template directive on line {line}"),
                )?;
                st.frames.push(TemplateBlockFrame {
                    entry_scopes: st.scopes.clone(),
                    entry_brace_depth: st.brace_depth,
                    entry_paren_depth: st.paren_depth,
                    in_match_preamble: is_match,
                    has_else_or_cases: is_match,
                    all_arms_can_continue_cond_chain: true,
                    agreed_section: None,
                });
                idx = idx.saturating_add(1);
            }
            StreamEvent::DirectiveArmReset {
                is_else_or_case,
                line,
            } => {
                handle_directive_arm_reset(unit, is_else_or_case, line, &mut st)?;
                idx = idx.saturating_add(1);
            }
            StreamEvent::DirectiveClose { line } => {
                handle_directive_close(unit, line, &mut st)?;
                idx = idx.saturating_add(1);
            }
            StreamEvent::Token(ref tok) => {
                idx = step_token_in_stream(unit, events, idx, tok, header, &mut st)?;
            }
        }
    }

    ensure_no_dangling_modifiers(
        unit,
        st.pending_cond_attr,
        st.pending_visibility,
        "end of unit",
    )
}

fn record_arm_chain_outcome(frame: &mut TemplateBlockFrame, arm_sec: Option<TopLevelSection>) {
    match arm_sec {
        Some(sec) => match frame.agreed_section {
            None => frame.agreed_section = Some(sec),
            Some(prev) if prev != sec => frame.all_arms_can_continue_cond_chain = false,
            Some(_) => {}
        },
        None => frame.all_arms_can_continue_cond_chain = false,
    }
}

fn handle_directive_arm_reset(
    unit: &str,
    is_else_or_case: bool,
    line: usize,
    st: &mut TokenStreamState,
) -> Result<()> {
    ensure_no_dangling_modifiers(
        unit,
        st.pending_cond_attr,
        st.pending_visibility,
        &format!("template branch boundary on line {line}"),
    )?;
    let arm_sec = arm_continuable_section(&st.scopes);
    if let Some(frame) = st.frames.last_mut() {
        if frame.in_match_preamble {
            frame.in_match_preamble = false;
        } else {
            record_arm_chain_outcome(frame, arm_sec);
        }
        if is_else_or_case {
            frame.has_else_or_cases = true;
        }
        st.scopes.clone_from(&frame.entry_scopes);
        st.brace_depth = frame.entry_brace_depth;
        st.paren_depth = frame.entry_paren_depth;
    }
    Ok(())
}

fn handle_directive_close(unit: &str, line: usize, st: &mut TokenStreamState) -> Result<()> {
    ensure_no_dangling_modifiers(
        unit,
        st.pending_cond_attr,
        st.pending_visibility,
        &format!("template block end on line {line}"),
    )?;
    let last_arm_sec = arm_continuable_section(&st.scopes);
    if let Some(mut frame) = st.frames.pop() {
        if frame.in_match_preamble {
            frame.all_arms_can_continue_cond_chain = false;
        } else {
            record_arm_chain_outcome(&mut frame, last_arm_sec);
        }
        let exhaustive = frame.has_else_or_cases;
        if exhaustive
            && frame.all_arms_can_continue_cond_chain
            && let Some(sec) = frame.agreed_section
            && let Some(cur) = st.scopes.last_mut()
        {
            cur.chain = ScopeChainState::Known {
                section: sec,
                cond: Some(CondAttrKind::Elif),
            };
        } else if !exhaustive
            && arm_continuable_section(&frame.entry_scopes).is_none()
            && let Some(cur) = st.scopes.last_mut()
            && let Some(ent) = frame.entry_scopes.last()
        {
            cur.chain = ent.chain;
        } else if let Some(cur) = st.scopes.last_mut() {
            cur.chain = ScopeChainState::BrokenByTemplateBranch;
        }
    }
    Ok(())
}

fn step_token_in_stream(
    unit: &str,
    events: &[StreamEvent<'_>],
    idx: usize,
    tok: &Token<'_>,
    header: &Header,
    st: &mut TokenStreamState,
) -> Result<usize> {
    if !matches!(tok.kind, TokenKind::At | TokenKind::Ident(KW_ELSE_STMT))
        && let Some(cur) = st.scopes.last_mut()
    {
        cur.after_wgsl_if_close = false;
    }
    let at_head = st.scopes.last().is_some_and(|s| s.at_item_head);
    let in_module_or_compound = st
        .scopes
        .last()
        .is_some_and(|s| matches!(s.kind, ScopeKind::Module | ScopeKind::CompoundGlobal));

    match tok.kind {
        TokenKind::At => step_at_token(unit, events, idx, tok.line, at_head, header, st),
        TokenKind::Ident(KW_PUBLIC) if in_module_or_compound && st.paren_depth == 0 && at_head => {
            record_visibility_modifier(unit, tok.line, KW_PUBLIC, &mut st.pending_visibility)?;
            Ok(idx.saturating_add(1))
        }
        TokenKind::Ident(KW_PRIVATE) if in_module_or_compound && st.paren_depth == 0 && at_head => {
            record_visibility_modifier(unit, tok.line, KW_PRIVATE, &mut st.pending_visibility)?;
            Ok(idx.saturating_add(1))
        }
        TokenKind::Ident(KW_IMPORT) => step_import_token(unit, events, idx, tok.line, st),
        TokenKind::OpenBrace => {
            step_open_brace(unit, at_head, st)?;
            Ok(idx.saturating_add(1))
        }
        TokenKind::CloseBrace => {
            ensure_no_dangling_modifiers(unit, st.pending_cond_attr, st.pending_visibility, "`}`")?;
            st.brace_depth = st.brace_depth.saturating_sub(1);
            let popped_if_body = if st.scopes.len() > 1 {
                st.scopes.pop().is_some_and(|popped| {
                    matches!(
                        popped.kind,
                        ScopeKind::Statements {
                            is_wgsl_if_body: true
                        }
                    )
                })
            } else {
                false
            };
            if let Some(cur) = st.scopes.last_mut() {
                cur.angle_depth = 0;
                cur.pending_construct = PendingConstruct::None;
                cur.after_wgsl_if_close = popped_if_body;
                cur.at_item_head = matches!(
                    cur.kind,
                    ScopeKind::Module | ScopeKind::CompoundGlobal | ScopeKind::Statements { .. }
                );
            }
            Ok(idx.saturating_add(1))
        }
        TokenKind::OpenParen => {
            step_open_paren(unit, st)?;
            Ok(idx.saturating_add(1))
        }
        TokenKind::CloseParen => {
            ensure_no_dangling_modifiers(unit, st.pending_cond_attr, st.pending_visibility, "`)`")?;
            st.paren_depth = st.paren_depth.saturating_sub(1);
            if st.scopes.len() > 1 {
                st.scopes.pop();
            }
            if let Some(cur) = st.scopes.last_mut()
                && cur.pending_construct == PendingConstruct::FnBeforeParams
            {
                cur.pending_construct = PendingConstruct::FnAfterParams;
            }
            Ok(idx.saturating_add(1))
        }
        TokenKind::LessThan => {
            if let Some(cur) = st.scopes.last_mut()
                && cur.kind == ScopeKind::CommaItems
            {
                cur.angle_depth = cur.angle_depth.saturating_add(1);
            }
            st.pending_cond_attr = None;
            st.pending_visibility = None;
            Ok(idx.saturating_add(1))
        }
        TokenKind::GreaterThan => {
            if let Some(cur) = st.scopes.last_mut()
                && cur.kind == ScopeKind::CommaItems
            {
                cur.angle_depth = cur.angle_depth.saturating_sub(1);
            }
            st.pending_cond_attr = None;
            st.pending_visibility = None;
            Ok(idx.saturating_add(1))
        }
        TokenKind::Semi => {
            ensure_no_dangling_modifiers(unit, st.pending_cond_attr, st.pending_visibility, "`;`")?;
            if let Some(cur) = st.scopes.last_mut() {
                cur.angle_depth = 0;
                cur.pending_construct = PendingConstruct::None;
                match cur.kind {
                    ScopeKind::Module
                    | ScopeKind::CompoundGlobal
                    | ScopeKind::Statements { .. } => {
                        cur.at_item_head = true;
                    }
                    ScopeKind::CommaItems | ScopeKind::ExprParens => {
                        cur.at_item_head = false;
                    }
                }
            }
            Ok(idx.saturating_add(1))
        }
        TokenKind::Comma => {
            ensure_no_dangling_modifiers(unit, st.pending_cond_attr, st.pending_visibility, "`,`")?;
            if let Some(cur) = st.scopes.last_mut()
                && cur.kind == ScopeKind::CommaItems
                && cur.angle_depth == 0
            {
                cur.at_item_head = true;
            }
            Ok(idx.saturating_add(1))
        }
        TokenKind::Ident(ident) => {
            step_ident_token(unit, ident, tok.line, at_head, st)?;
            Ok(idx.saturating_add(1))
        }
        _ => {
            if at_head && let Some(cur) = st.scopes.last_mut() {
                check_scope_cond_chain(
                    unit,
                    TopLevelSection::Declaration,
                    st.pending_cond_attr,
                    &mut cur.chain,
                )?;
                cur.at_item_head = false;
            }
            st.pending_cond_attr = None;
            st.pending_visibility = None;
            Ok(idx.saturating_add(1))
        }
    }
}

fn step_at_token(
    unit: &str,
    events: &[StreamEvent<'_>],
    idx: usize,
    tok_line: usize,
    at_head: bool,
    header: &Header,
    st: &mut TokenStreamState,
) -> Result<usize> {
    if let Some((vis, _)) = st.pending_visibility {
        return Err(Error::new(
            unit,
            tok_line,
            ErrorKind::InvalidWeslCondAttr {
                attr: "@attribute".to_owned(),
                reason: format!("attributes must precede `{vis}` visibility modifier in WESL"),
            },
        ));
    }
    let (parsed_cond, next_idx) = validate_attribute_at(unit, events, idx, header)?;
    if let Some(cond_kind) = parsed_cond {
        if !at_head {
            return Err(Error::new(
                unit,
                tok_line,
                ErrorKind::InvalidWeslCondAttr {
                    attr: cond_kind.attr_spelling().to_owned(),
                    reason: format!(
                        "`{}` may only annotate declarations, statements, struct members, or function parameters",
                        cond_kind.attr_spelling()
                    ),
                },
            ));
        }
        if st.pending_cond_attr.is_some() {
            return Err(Error::new(
                unit,
                tok_line,
                ErrorKind::InvalidWeslCondAttr {
                    attr: cond_kind.attr_spelling().to_owned(),
                    reason:
                        "at most one `@if`, `@elif`, or `@else` attribute may annotate a single item"
                            .to_owned(),
                },
            ));
        }
        st.pending_cond_attr = Some((cond_kind, tok_line));
    }
    Ok(next_idx)
}

fn step_import_token(
    unit: &str,
    events: &[StreamEvent<'_>],
    idx: usize,
    tok_line: usize,
    st: &mut TokenStreamState,
) -> Result<usize> {
    if st.brace_depth > 0 || st.paren_depth > 0 {
        let snippet = format_import_snippet(events, idx);
        return Err(Error::new(
            unit,
            tok_line,
            ErrorKind::ImportInsideBlock { statement: snippet },
        ));
    }
    if let Some(cur) = st.scopes.last_mut() {
        check_scope_cond_chain(
            unit,
            TopLevelSection::Import,
            st.pending_cond_attr,
            &mut cur.chain,
        )?;
        cur.at_item_head = true;
    }
    st.pending_cond_attr = None;
    st.pending_visibility = None;
    consume_and_validate_import(unit, events, idx, tok_line)
}

fn step_open_brace(unit: &str, at_head: bool, st: &mut TokenStreamState) -> Result<()> {
    if let Some((vis, line)) = st.pending_visibility.take() {
        return Err(Error::new(
            unit,
            line,
            ErrorKind::InvalidWeslImport {
                message: format!(
                    "`{vis}` visibility modifier cannot annotate a `{}` block",
                    "{ ... }"
                ),
            },
        ));
    }
    let mut child_kind = ScopeKind::Statements {
        is_wgsl_if_body: false,
    };
    if let Some(cur) = st.scopes.last_mut() {
        if at_head {
            check_scope_cond_chain(
                unit,
                TopLevelSection::Declaration,
                st.pending_cond_attr,
                &mut cur.chain,
            )?;
            cur.at_item_head = false;
            if matches!(cur.kind, ScopeKind::Module | ScopeKind::CompoundGlobal) {
                child_kind = ScopeKind::CompoundGlobal;
            }
        } else {
            match cur.pending_construct {
                PendingConstruct::Struct => {
                    child_kind = ScopeKind::CommaItems;
                }
                PendingConstruct::WgslIf => {
                    child_kind = ScopeKind::Statements {
                        is_wgsl_if_body: true,
                    };
                }
                PendingConstruct::None
                | PendingConstruct::FnBeforeParams
                | PendingConstruct::FnAfterParams => {}
            }
        }
        cur.pending_construct = PendingConstruct::None;
    }
    st.pending_cond_attr = None;
    st.brace_depth = st.brace_depth.saturating_add(1);
    st.scopes.push(LexicalScope {
        kind: child_kind,
        chain: ScopeChainState::StartOfScope,
        at_item_head: true,
        angle_depth: 0,
        pending_construct: PendingConstruct::None,
        after_wgsl_if_close: false,
    });
    Ok(())
}

fn step_open_paren(unit: &str, st: &mut TokenStreamState) -> Result<()> {
    if let Some((cond, line)) = st.pending_cond_attr.take() {
        return Err(Error::new(
            unit,
            line,
            ErrorKind::InvalidWeslCondAttr {
                attr: cond.attr_spelling().to_owned(),
                reason: format!(
                    "`{}` cannot annotate a parenthesized expression or assignment target",
                    cond.attr_spelling()
                ),
            },
        ));
    }
    if let Some((vis, line)) = st.pending_visibility.take() {
        return Err(Error::new(
            unit,
            line,
            ErrorKind::InvalidWeslImport {
                message: format!("`{vis}` visibility modifier cannot precede `(`"),
            },
        ));
    }
    let mut child_kind = ScopeKind::ExprParens;
    let mut child_at_head = false;
    if let Some(cur) = st.scopes.last_mut() {
        cur.at_item_head = false;
        match cur.pending_construct {
            PendingConstruct::FnBeforeParams => {
                child_kind = ScopeKind::CommaItems;
                child_at_head = true;
            }
            PendingConstruct::None
            | PendingConstruct::Struct
            | PendingConstruct::FnAfterParams
            | PendingConstruct::WgslIf => {}
        }
    }
    st.paren_depth = st.paren_depth.saturating_add(1);
    st.scopes.push(LexicalScope {
        kind: child_kind,
        chain: ScopeChainState::StartOfScope,
        at_item_head: child_at_head,
        angle_depth: 0,
        pending_construct: PendingConstruct::None,
        after_wgsl_if_close: false,
    });
    Ok(())
}

fn step_ident_token(
    unit: &str,
    ident: &str,
    tok_line: usize,
    at_head: bool,
    st: &mut TokenStreamState,
) -> Result<()> {
    if let Some((vis, vis_line)) = st.pending_visibility.take()
        && matches!(
            ident,
            KW_ENABLE | KW_REQUIRES | KW_DIAGNOSTIC | KW_CONST_ASSERT
        )
    {
        return Err(Error::new(
            unit,
            vis_line,
            ErrorKind::InvalidWeslImport {
                message: format!("`{vis}` visibility modifier is not permitted on `{ident}`"),
            },
        ));
    }
    if let Some(cur) = st.scopes.last_mut() {
        if ident == KW_ELSE_STMT && cur.after_wgsl_if_close {
            if let Some((cond, cond_line)) = st.pending_cond_attr.take() {
                return Err(Error::new(
                    unit,
                    cond_line,
                    ErrorKind::InvalidWeslCondAttr {
                        attr: cond.attr_spelling().to_owned(),
                        reason: format!(
                            "`{}` cannot annotate a WGSL `else` clause; place it on the `if` statement or inside `{{ ... }}`",
                            cond.attr_spelling()
                        ),
                    },
                ));
            }
            cur.after_wgsl_if_close = false;
            cur.at_item_head = false;
            cur.pending_construct = PendingConstruct::WgslIf;
            return Ok(());
        }
        cur.after_wgsl_if_close = false;

        if at_head && st.brace_depth > 0 && matches!(ident, KW_ENABLE | KW_REQUIRES | KW_DIAGNOSTIC)
        {
            return Err(Error::new(
                unit,
                tok_line,
                ErrorKind::InvalidWeslCondAttr {
                    attr: ident.to_owned(),
                    reason: format!(
                        "global directive `{ident}` is only permitted at module scope (use `@if(...) {ident} ...;` outside `{{ ... }}`)"
                    ),
                },
            ));
        }

        if at_head {
            let section = if st.brace_depth == 0
                && st.paren_depth == 0
                && matches!(ident, KW_ENABLE | KW_REQUIRES | KW_DIAGNOSTIC)
            {
                TopLevelSection::Directive
            } else {
                TopLevelSection::Declaration
            };
            check_scope_cond_chain(unit, section, st.pending_cond_attr, &mut cur.chain)?;
            cur.at_item_head = false;
            cur.pending_construct = match ident {
                KW_STRUCT => PendingConstruct::Struct,
                KW_FN => PendingConstruct::FnBeforeParams,
                KW_IF_STMT => PendingConstruct::WgslIf,
                _ => PendingConstruct::None,
            };
        } else if ident == KW_IF_STMT && cur.pending_construct == PendingConstruct::WgslIf {
            // `else if <cond> { ... }` keeps `PendingConstruct::WgslIf`.
        }
    }
    st.pending_cond_attr = None;
    Ok(())
}

fn record_visibility_modifier(
    unit: &str,
    line: usize,
    vis: &'static str,
    pending_visibility: &mut Option<(&'static str, usize)>,
) -> Result<()> {
    if let Some((prev_vis, _)) = *pending_visibility {
        return Err(Error::new(
            unit,
            line,
            ErrorKind::InvalidWeslImport {
                message: format!("duplicate visibility modifier `{vis}` after `{prev_vis}`"),
            },
        ));
    }
    *pending_visibility = Some((vis, line));
    Ok(())
}

/// Enforces WESL's rule that `@elif` and `@else` in any lexical scope (module, `{ ... }`, `( ... )`)
/// must immediately follow an `@if` or `@elif` in the same `TranslationUnit` section.
fn check_scope_cond_chain(
    unit: &str,
    section: TopLevelSection,
    current_cond: Option<(CondAttrKind, usize)>,
    chain_state: &mut ScopeChainState,
) -> Result<()> {
    if let Some((kind @ (CondAttrKind::Elif | CondAttrKind::Else), line)) = current_cond {
        match *chain_state {
            ScopeChainState::StartOfScope => {
                return Err(Error::new(
                    unit,
                    line,
                    ErrorKind::InvalidWeslCondAttr {
                        attr: kind.attr_spelling().to_owned(),
                        reason: format!("`{}` has no preceding `@if` item", kind.attr_spelling()),
                    },
                ));
            }
            ScopeChainState::BrokenByInclude => {
                return Err(Error::new(
                    unit,
                    line,
                    ErrorKind::InvalidWeslCondAttr {
                        attr: kind.attr_spelling().to_owned(),
                        reason: format!(
                            "`{}` cannot continue an `@if` chain across `//!include`",
                            kind.attr_spelling()
                        ),
                    },
                ));
            }
            ScopeChainState::Known {
                section: prev_sec,
                cond: prev_cond,
            } => {
                if prev_sec != section {
                    return Err(Error::new(
                        unit,
                        line,
                        ErrorKind::InvalidWeslCondAttr {
                            attr: kind.attr_spelling().to_owned(),
                            reason: "WESL `@if`/`@elif`/`@else` chains cannot cross between `import`, directive (`enable`/`requires`/`diagnostic`), and declaration sections".to_owned(),
                        },
                    ));
                }
                if !matches!(prev_cond, Some(CondAttrKind::If | CondAttrKind::Elif)) {
                    return Err(Error::new(
                        unit,
                        line,
                        ErrorKind::InvalidWeslCondAttr {
                            attr: kind.attr_spelling().to_owned(),
                            reason: format!(
                                "`{}` must immediately follow an `@if` or `@elif` item",
                                kind.attr_spelling()
                            ),
                        },
                    ));
                }
            }
            ScopeChainState::BrokenByTemplateBranch => {
                return Err(Error::new(
                    unit,
                    line,
                    ErrorKind::InvalidWeslCondAttr {
                        attr: kind.attr_spelling().to_owned(),
                        reason: format!(
                            "`{}` cannot continue an `@if` chain across a template conditional block unless every branch ends with `@if` or `@elif` in the same section",
                            kind.attr_spelling()
                        ),
                    },
                ));
            }
        }
    }
    *chain_state = ScopeChainState::Known {
        section,
        cond: current_cond.map(|(k, _)| k),
    };
    Ok(())
}

#[cfg(test)]
mod tests;
